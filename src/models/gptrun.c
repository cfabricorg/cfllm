#include "../experts.h"
// GPT-OSS 20B. BF16 attention and head and all selected MXFP4 experts
// execute on the device. Host KV rows and routing follow the Metal profile.
#include "gptrun.h"
#include "gptoss.h"
#include "qtoken.h"
#include "../kernels/linear.h"
#include "../kernels/dense.h"
#include "../config.h"
#include "../guide.h"
#include "../timing.h"
#include "../speculative.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { D=GPT_WIDTH, KV=512, QUERY=4096, WINDOW=128, TILE=32 };
static GptWeights weights;
static Linear project;
static LinearAttention gpu_attend;
static int capacity,vocab;
static struct {
    int pos,cap,next,pending,cached;
    int remaining;
    CfLookup lookup;
    int tokens[131072];
    unsigned rng;
    Sampling sampling;
    float *kv,*scores;
    float x[TILE*D],norm[TILE*D],query[TILE*QUERY],mix[TILE*QUERY],out[TILE*D];
    float batch[TILE*D],gate[TILE*D],up[TILE*D],routed[TILE*GPT_TOP*D];
    float logits[GPT_VOCAB];
} seq;

// Each expert appears at most once per token. Gather its prompt rows into
// a single projection, then add contributions in the original top-k order.
static int experts(const GptMoe *m,int n,const int *tokens) {
    int ids[TILE*GPT_TOP],slots[TILE],used[GPT_EXPERTS]={0};
    float scores[TILE*GPT_TOP];
    int layer=m-weights.layers;
    int top=expert_policy.top ? expert_policy.top : GPT_TOP;
    if (top>GPT_TOP || GPT_EXPERTS-expert_policy.masked[layer]<top) return 1;
    const unsigned char *drop=expert_policy.masked[layer] ? expert_policy.drop[layer] : NULL;
    for (int i=0;i<n;i++) {
        gpt_route_selected(m,seq.x+i*D,seq.norm+i*D,ids+i*top,scores+i*top,top,drop);
        if (expert_probe) expert_probe(seq.pos+i,layer,tokens[i],ids+i*top,scores+i*top,top);
        for (int k=0;k<top;k++) used[ids[i*top+k]]=1;
    }
    for (int e=0;e<GPT_EXPERTS;e++) {
        if (!used[e]) continue;
        int count=0,base=e*D;
        long offset=(long)base*GPT_ROW;
        for (int k=0;k<n*top;k++) if (ids[k]==e) {
            if (n>1) memcpy(seq.batch+count*D,seq.norm+(k/top)*D,D*sizeof(float));
            slots[count++]=k;
        }
        const float *input=n==1 ? seq.norm : seq.batch;
        if (project(LINEAR_MXFP4,m->gate+offset,NULL,1,D,D,input,seq.gate,count) ||
            project(LINEAR_MXFP4,m->up+offset,NULL,1,D,D,input,seq.up,count)) return 1;
        for (int i=0;i<count;i++) for (int j=0;j<D;j++) {
            int at=i*D+j;
            float gate=fminf(seq.gate[at]+m->gate_bias[base+j],7);
            float up=fmaxf(-7,fminf(7,seq.up[at]+m->up_bias[base+j]));
            seq.gate[at]=(up+1)*gate/(1+expf(-1.702f*gate));
        }
        if (project(LINEAR_MXFP4,m->down+offset,NULL,1,D,D,seq.gate,seq.out,count)) return 1;
        for (int i=0;i<count;i++) {
            int k=slots[i];
            for (int j=0;j<D;j++)
                seq.routed[k*D+j]=scores[k]*(seq.out[i*D+j]+m->down_bias[base+j]);
        }
    }
    for (int k=0;k<n*top;k++) for (int j=0;j<D;j++)
        seq.x[(k/top)*D+j]+=seq.routed[k*D+j];
    return 0;
}

// A sink contributes to the denominator but carries no value vector.
static void attend(const GptAttention *a,const float *keys,const float *values,int first,int pos,int row) {
    for (int h=0;h<64;h++) {
        float *q=seq.query+row*QUERY+h*64,*out=seq.mix+row*QUERY+h*64;
        int offset=(h/8)*64;
        float high=a->sinks[h];
        for (int t=first;t<=pos;t++) {
            const float *k=keys+t*KV+offset;
            float dot=0;
            for (int j=0;j<64;j++) dot+=q[j]*k[j];
            seq.scores[t]=dot*0.125f;
            if (seq.scores[t]>high) high=seq.scores[t];
        }
        float mass=expf(a->sinks[h]-high);
        memset(out,0,64*sizeof(float));
        for (int t=first;t<=pos;t++) {
            float weight=expf(seq.scores[t]-high);
            mass+=weight;
            const float *v=values+t*KV+offset;
            for (int j=0;j<64;j++) out[j]+=weight*v[j];
        }
        for (int j=0;j<64;j++) out[j]/=mass;
    }
}

static int forward(const int *tokens,int n) {
    if (n<1 || n>TILE || seq.pos>seq.cap-n) return 1;
    float angles[TILE*64];
    for (int i=0;i<n;i++) {
        if (tokens[i]<0 || tokens[i]>=GPT_VOCAB) return 1;
        const unsigned short *row=weights.embedding+(long)tokens[i]*D;
        for (int j=0;j<D;j++) seq.x[i*D+j]=__builtin_cfabric_bf16(row[j]);
        for (int j=0;j<32;j++) {
            float ramp=fminf(1,fmaxf(0,(j-8)*0.1f));
            float angle=(seq.pos+i)*powf(150000,-j/32.0f)*(1-ramp*31/32);
            angles[i*64+j]=cosf(angle)*1.34657359f;
            angles[i*64+32+j]=sinf(angle)*1.34657359f;
        }
    }
    long span=(long)seq.cap*KV;
    for (int l=0;l<GPT_LAYERS;l++) {
        const GptAttention *a=weights.attn+l;
        float *keys=seq.kv+l*2*span,*values=keys+span;
        float *k=keys+seq.pos*KV, *v=values+seq.pos*KV;
        for (int i=0;i<n;i++) cf_rms_row(seq.x+i*D,a->norm,seq.norm+i*D,D,1e-5f);
        if (project(LINEAR_BF16,a->q,NULL,1,QUERY,D,seq.norm,seq.query,n) ||
            project(LINEAR_BF16,a->k,NULL,1,KV,D,seq.norm,k,n) ||
            project(LINEAR_BF16,a->v,NULL,1,KV,D,seq.norm,v,n)) return 1;
        for (int i=0;i<n;i++) {
            float *q=seq.query+i*QUERY;
            for (int j=0;j<QUERY;j++) q[j]+=a->qb[j];
            for (int j=0;j<KV;j++) { k[i*KV+j]+=a->kb[j]; v[i*KV+j]+=a->vb[j]; }
            for (int j=0;j<QUERY;j+=64) cf_rotate_halves(q+j,angles+i*64,32);
            for (int j=0;j<KV;j+=64) cf_rotate_halves(k+i*KV+j,angles+i*64,32);
        }
        int handled=gpu_attend ? gpu_attend(l,seq.pos,n,seq.query,keys,values,
                                             seq.mix,a->sinks,l%2 ? 0 : WINDOW) : 0;
        if (handled<0) return 1;
        if (!handled) for (int i=0;i<n;i++) {
            int pos=seq.pos+i;
            int first=!(l%2) && pos>=WINDOW ? pos-WINDOW+1 : 0;
            attend(a,keys,values,first,pos,i);
        }
        if (project(LINEAR_BF16,a->out,NULL,1,D,QUERY,seq.mix,seq.out,n)) return 1;
        for (int i=0;i<n;i++) for (int j=0;j<D;j++) seq.x[i*D+j]+=seq.out[i*D+j]+a->ob[j];
        if (experts(weights.layers+l,n,tokens)) return 1;
    }
    memcpy(seq.tokens+seq.pos,tokens,n*sizeof(int));
    seq.pos+=n;
    return 0;
}

// A numeric budget keeps a prefix and the entire Harmony control tail.
static int original_id(int row) {
    int first=vocab-(GPT_VOCAB-199998);
    return row<first ? row : row+GPT_VOCAB-vocab;
}

static const char *piece_at(void *unused,int row,size_t *len) {
    row=original_id(row);
    if (row>=199998) return NULL;
    const char *s=q_piece(row);
    *len=strlen(s);
    return s;
}

static int predict(int row) {
    cf_rms_row(seq.x+row*D,weights.norm,seq.norm,D,1e-5f);
    if (!output_allowed && vocab==GPT_VOCAB && !seq.sampling.guide && (!seq.sampling.temperature || seq.sampling.top_k==1))
        return linear_greedy(LINEAR_BF16,weights.output,vocab,D,seq.norm,&seq.next);
    int first=vocab==GPT_VOCAB ? vocab : vocab-(GPT_VOCAB-199998);
    if (project(LINEAR_BF16,weights.output,NULL,1,first,D,seq.norm,seq.logits,1)) return 1;
    if (first<vocab && project(LINEAR_BF16,weights.output+199998L*D,NULL,1,vocab-first,D,
                               seq.norm,seq.logits+first,1)) return 1;
    int id=sample_row(&seq.sampling,&seq.rng,seq.logits,vocab,piece_at,NULL);
    if (id<0) return 1;
    seq.next=original_id(id);
    return 0;
}

int gpt_start(const char *path,int device,int context,int rows) {
    if (context<1 || context>131072 || (rows && rows<4096) || rows>GPT_VOCAB) {
        fprintf(stderr,"Invalid GPT-OSS context or vocabulary budget\n");
        return 1;
    }
    if (gpt_open(path,&weights)) return 1;
    if (gpt_tokenizer(weights.mapping,weights.size,weights.tokens_offset)) {
        fprintf(stderr,"Invalid GPT-OSS o200k vocabulary or unavailable PCRE2 runtime\n");
        return 1;
    }
    capacity=context;
    vocab=rows ? rows : GPT_VOCAB;
    project=linear_open(device,0);
    if (!project) return 1;
    gpu_attend=linear_attention(GPT_LAYERS,KV,capacity);
    if (!quiet) fprintf(stderr,"GPT-OSS 20B %s BF16 and MXFP4 projections on device 0\n",
                        device==DEVICE_HIP ? "HIP" : "CUDA");
    return 0;
}

static int marker(QTokens *t,int id) {
    if (t->count==t->capacity) return 1;
    t->ids[t->count++]=id;
    return 0;
}

void gpt_end(void) {
    free(seq.kv);
    free(seq.scores);
    seq.kv=seq.scores=NULL;
    seq.pos=seq.cap=seq.cached=0;
    seq.sampling.guide=NULL;
}

int gpt_cached(void) { return seq.cached; }

// Keep a single exact token prefix between requests. Grow each layer's
// stride from the back so unread cache rows survive a moving realloc.
static int reserve(int need,int keep) {
    if (need<=seq.cap) return 0;
    int cap=seq.cap ? 2*seq.cap : 256;
    if (cap<need) cap=need;
    if (cap>capacity) cap=capacity;
    float *kv=realloc(seq.kv,(long)cap*2*GPT_LAYERS*KV*sizeof(float));
    if (!kv) return 1;
    seq.kv=kv;
    if (!seq.scores) seq.scores=malloc(capacity*sizeof(float));
    if (!seq.scores) return 1;
    if (keep) for (long i=2*GPT_LAYERS-1;i>0;i--)
        memmove(kv+i*cap*KV,kv+i*seq.cap*KV,keep*KV*sizeof(float));
    seq.cap=cap;
    return 0;
}

void gpt_finish(void) {
    seq.sampling.guide=NULL;
    seq.pending=0;
}

// The gateway turns tool history into text before rendering. Keep Harmony
// roles and channel markers separate from all client-supplied content.
static int turn(QTokens *t,const char *role,const char *content) {
    int assistant=!strcmp(role,"assistant");
    return marker(t,200006) || q_text(t,role) ||
        (assistant && (marker(t,200005) || q_text(t,"final"))) ||
        marker(t,200008) || q_text(t,content) || marker(t,200007);
}

static int final_prefix(QTokens *t) {
    return marker(t,200006) || q_text(t,"assistant") ||
        marker(t,200005) || q_text(t,"final") || marker(t,200008);
}

int gpt_seed_example(CfMemory *memory,TrainChat *row,int index) {
    QTokens t={0};
    const char *roles[]={"system","user","assistant"};
    int bad=q_tokens(&t,capacity);
    for (int i=0;!bad && i<index;i++) {
        const TrainMessage *m=row->items+i;
        bad=m->role==TrainTool || turn(&t,roles[m->role],m->content);
    }
    bad=bad || final_prefix(&t);
    int start=t.count;
    bad=bad || q_text(&t,row->items[index].content) || t.count<=start;
    if (!bad) cf_memory_seed(memory,t.ids,start,t.count-start);
    q_tokens_free(&t);
    return bad;
}

static int prefill_ids(const int *ids,int count) {
    int last=-1;
    while (seq.pos<count) {
        int n=count-seq.pos;
        if (n>TILE) n=TILE;
        if (forward(ids+seq.pos,n)) return -1;
        last=n-1;
    }
    return last;
}

// Serial greedy continuation keeps speculative or replayed rows out of
// the probe. Return the number of prompt positions, including Harmony.
int gpt_probe(const char *text,const int *ids,int count,int generate) {
    if (!expert_probe || seq.pos) return -1;
    QTokens t={0};
    int result=-1;
    if (!ids) {
        if (q_tokens(&t,capacity) || turn(&t,"user",text) || final_prefix(&t)) goto done;
        ids=t.ids;
        count=t.count;
    }
    if (count<1 || count>capacity-generate || reserve(count+generate,0)) goto done;
    int last=prefill_ids(ids,count);
    if (last<0) goto done;
    for (int i=0;i<generate;i++) {
        if (predict(last)) goto done;
        if (seq.next>=199998) break;
        if (forward(&seq.next,1)) goto done;
        last=0;
    }
    result=count;
done:
    q_tokens_free(&t);
    return result;
}

int gpt_begin(const char *input,int chat,int limit,const Sampling *sampling) {
    QTokens t={0};
    int result=-1;
    if (q_tokens(&t,capacity)) { result=-2; goto done; }
    if ((chat ? q_history(&t,input,turn) : turn(&t,"user",input)) ||
        final_prefix(&t) ||
        limit<1 || limit>capacity-t.count+1) goto done;
    seq.sampling=*sampling;
    seq.remaining=limit;
    const char *disable=getenv("CFLLM_GPT_NO_DRAFT");
    cf_lookup_init_scored(&seq.lookup,sampling,disable || getenv("CFLLM_GPT_SERIAL") ? 0 : 4);
    seq.rng=sampling->seed<0 ? (unsigned)time(NULL) : (unsigned)sampling->seed;
    int keep=0;
    // Replay the last prompt row even on a full match for fresh logits.
    while (keep<seq.pos && keep<t.count-1 && seq.tokens[keep]==t.ids[keep]) keep++;
    seq.pending=0;
    result=-2;
    if (reserve(t.count+limit-1,keep)) goto done;
    seq.cached=seq.pos=keep;
    int last=prefill_ids(t.ids,t.count);
    if (last>=0 && !predict(last)) result=t.count;
done:
    q_tokens_free(&t);
    if (result<0) gpt_end();
    return result;
}

void gpt_learn_begin(CfMemory *memory) {
    cf_lookup_begin(&seq.lookup,memory,seq.tokens,seq.pos);
    if (seq.lookup.memory) seq.lookup.width=TILE;
}

void gpt_learn_finish(void) { cf_lookup_finish(&seq.lookup); }

static int advance_gpt(void) {
    CfLookup *d=&seq.lookup;
    int id=cf_lookup_take(d);
    if (id>=0) { seq.next=id; return 0; }
    int start=seq.pos,room=seq.remaining;
    if (gpu_attend) room=linear_verify_room(start,room);
    seq.tokens[start]=seq.next;
    int rows=cf_lookup_plan(d,seq.tokens,start+1,room,vocab<199998 ? vocab : 199998,-1,-1);
    if (rows==1) return forward(&seq.next,1) || predict(0);
    if (forward(d->ids,rows)) return 1;
    // One read of the BF16 head can score four greedy target rows.
    // Sampled proposals still consume draws only up to the correction.
    int reduced=-1;
    if (!d->sampled && !output_allowed && vocab==GPT_VOCAB) {
        for (int i=0;i<rows;i++)
            cf_rms_row(seq.x+i*D,weights.norm,seq.norm+i*D,D,1e-5f);
        reduced=linear_greedy_rows(LINEAR_BF16,weights.output,vocab,D,seq.norm,d->ready,rows);
        if (reduced>0) return 1;
    }
    for (int i=0;reduced<0 && i<rows;i++) {
        if (predict(i)) return 1;
        d->ready[i]=seq.next;
        if (i+1<rows && seq.next!=d->ids[i+1]) break;
    }
    // All special IDs end generation and are excluded from proposals.
    // Invalid suffixes are outside pos on both host and device mirrors.
    int used=cf_lookup_commit(d,rows,-1,-1);
    seq.pos=start+used;
    seq.next=cf_lookup_take(d);
    if (d->trace) fprintf(stderr,"GPT-OSS lookup position=%d proposed=%d matched=%d source=%s\n",
                          start,rows-1,used-1,d->learned ? "learned" : "prompt");
    return 0;
}

int gpt_next(const char **piece) {
    if (!seq.remaining) return 0;
    if (seq.pending && advance_gpt()) {
        gpt_end();
        return -1;
    }
    int id=seq.next;
    if (id>=199998) return 0;
    *piece=q_piece(id);
    cf_lookup_emit(&seq.lookup,id);
    seq.remaining--;
    seq.pending=1;
    return 1;
}

int gpt_run(const char *prompt,int limit,const Sampling *sampling) {
    double start=seconds();
    int n=gpt_begin(prompt,0,limit,sampling);
    if (n<0) {
        fprintf(stderr,"%s\n",n==-1 ? "Invalid GPT-OSS prompt or context limit exceeded" : "GPT-OSS evaluation failed");
        return 1;
    }
    double first=seconds();
    int generated=0,bad=0;
    while (generated<limit) {
        const char *piece;
        int rc=gpt_next(&piece);
        if (!rc) break;
        if (rc<0 || fputs(piece,stdout)<0 || fflush(stdout)) { bad=1; break; }
        generated++;
    }
    bench_tokens(n,generated,start,first,seconds());
    gpt_end();
    linear_close();
    gpt_close(&weights);
    report_rate("GPT-OSS including prompt",start,generated);
    return bad || putchar('\n')==EOF;
}
