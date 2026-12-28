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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { D=GPT_WIDTH, KV=512, QUERY=4096, WINDOW=128 };
static GptWeights weights;
static Linear project;
static int capacity,vocab;
static struct {
    int pos,cap,next,pending;
    unsigned rng;
    Sampling sampling;
    float *kv,*scores;
    float x[D],norm[D],query[QUERY],mix[QUERY],gate[D],up[D],out[D],logits[GPT_VOCAB];
} seq;

static int experts(const GptMoe *m) {
    int ids[GPT_TOP];
    float scores[GPT_TOP];
    gpt_route(m,seq.x,seq.norm,ids,scores);
    for (int k=0;k<GPT_TOP;k++) {
        int base=ids[k]*D;
        long offset=(long)base*GPT_ROW;
        if (project(LINEAR_MXFP4,m->gate+offset,NULL,1,D,D,seq.norm,seq.gate,1) ||
            project(LINEAR_MXFP4,m->up+offset,NULL,1,D,D,seq.norm,seq.up,1)) return 1;
        for (int j=0;j<D;j++) {
            float gate=fminf(seq.gate[j]+m->gate_bias[base+j],7);
            float up=fmaxf(-7,fminf(7,seq.up[j]+m->up_bias[base+j]));
            seq.gate[j]=(up+1)*gate/(1+expf(-1.702f*gate));
        }
        if (project(LINEAR_MXFP4,m->down+offset,NULL,1,D,D,seq.gate,seq.out,1)) return 1;
        for (int j=0;j<D;j++) seq.x[j]+=scores[k]*(seq.out[j]+m->down_bias[base+j]);
    }
    return 0;
}

// A sink contributes to the denominator but carries no value vector.
static void attend(const GptAttention *a,const float *keys,const float *values,int first) {
    for (int h=0;h<64;h++) {
        float *q=seq.query+h*64,*out=seq.mix+h*64;
        int offset=(h/8)*64;
        float high=a->sinks[h];
        for (int t=first;t<=seq.pos;t++) {
            const float *k=keys+t*KV+offset;
            float dot=0;
            for (int j=0;j<64;j++) dot+=q[j]*k[j];
            seq.scores[t]=dot*0.125f;
            if (seq.scores[t]>high) high=seq.scores[t];
        }
        float mass=expf(a->sinks[h]-high);
        memset(out,0,64*sizeof(float));
        for (int t=first;t<=seq.pos;t++) {
            float weight=expf(seq.scores[t]-high);
            mass+=weight;
            const float *v=values+t*KV+offset;
            for (int j=0;j<64;j++) out[j]+=weight*v[j];
        }
        for (int j=0;j<64;j++) out[j]/=mass;
    }
}

static int forward(int token) {
    if (seq.pos>=seq.cap || token<0 || token>=GPT_VOCAB) return 1;
    const unsigned short *row=weights.embedding+(long)token*D;
    for (int j=0;j<D;j++) seq.x[j]=__builtin_cfabric_bf16(row[j]);
    float angles[64];
    for (int j=0;j<32;j++) {
        float ramp=fminf(1,fmaxf(0,(j-8)*0.1f));
        float angle=seq.pos*powf(150000,-j/32.0f)*(1-ramp*31/32);
        angles[j]=cosf(angle)*1.34657359f;
        angles[32+j]=sinf(angle)*1.34657359f;
    }
    long span=(long)seq.cap*KV;
    for (int l=0;l<GPT_LAYERS;l++) {
        const GptAttention *a=weights.attn+l;
        float *keys=seq.kv+l*2*span,*values=keys+span;
        float *k=keys+seq.pos*KV, *v=values+seq.pos*KV;
        cf_rms_row(seq.x,a->norm,seq.norm,D,1e-5f);
        if (project(LINEAR_BF16,a->q,NULL,1,QUERY,D,seq.norm,seq.query,1) ||
            project(LINEAR_BF16,a->k,NULL,1,KV,D,seq.norm,k,1) ||
            project(LINEAR_BF16,a->v,NULL,1,KV,D,seq.norm,v,1)) return 1;
        for (int j=0;j<QUERY;j++) seq.query[j]+=a->qb[j];
        for (int j=0;j<KV;j++) { k[j]+=a->kb[j]; v[j]+=a->vb[j]; }
        for (int j=0;j<QUERY;j+=64) cf_rotate_halves(seq.query+j,angles,32);
        for (int j=0;j<KV;j+=64) cf_rotate_halves(k+j,angles,32);
        int first=!(l%2) && seq.pos>=WINDOW ? seq.pos-WINDOW+1 : 0;
        attend(a,keys,values,first);
        if (project(LINEAR_BF16,a->out,NULL,1,D,QUERY,seq.mix,seq.out,1)) return 1;
        for (int j=0;j<D;j++) seq.x[j]+=seq.out[j]+a->ob[j];
        if (experts(weights.layers+l)) return 1;
    }
    seq.pos++;
    return 0;
}

static const char *piece_at(void *unused,int row,size_t *len) {
    if (row>=199998) return NULL;
    const char *s=q_piece(row);
    *len=strlen(s);
    return s;
}

static int predict(void) {
    cf_rms_row(seq.x,weights.norm,seq.norm,D,1e-5f);
    if (project(LINEAR_BF16,weights.output,NULL,1,vocab,D,seq.norm,seq.logits,1)) return 1;
    seq.next=sample_row(&seq.sampling,&seq.rng,seq.logits,vocab,piece_at,NULL);
    return seq.next<0;
}

int gpt_start(const char *path,int device,int context,int rows) {
    if (context<1 || context>131072 || rows<0 || rows>GPT_VOCAB || gpt_open(path,&weights)) {
        fprintf(stderr,"Expected a complete GPT-OSS 20B BF16/MXFP4 GGUF in %s\n",path);
        return 1;
    }
    if (gpt_tokenizer(weights.mapping,weights.size,weights.tokens_offset)) {
        fprintf(stderr,"Invalid GPT-OSS o200k vocabulary or unavailable PCRE2 runtime\n");
        return 1;
    }
    capacity=context;
    vocab=rows ? rows : GPT_VOCAB;
    project=linear_open(device,0);
    if (!project) return 1;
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
}

// The gateway turns tool history into text before rendering. Keep Harmony
// roles and channel markers separate from all client-supplied content.
static int turn(QTokens *t,const char *role,const char *content) {
    int assistant=!strcmp(role,"assistant");
    return marker(t,200006) || q_text(t,role) ||
        (assistant && (marker(t,200005) || q_text(t,"final"))) ||
        marker(t,200008) || q_text(t,content) || marker(t,200007);
}

int gpt_begin(const char *input,int chat,int limit,const Sampling *sampling) {
    QTokens t={0};
    int result=-1;
    if (q_tokens(&t,capacity)) { result=-2; goto done; }
    if ((chat ? q_history(&t,input,turn) : turn(&t,"user",input)) ||
        marker(&t,200006) || q_text(&t,"assistant") ||
        marker(&t,200005) || q_text(&t,"final") || marker(&t,200008) ||
        limit<1 || limit>capacity-t.count+1) goto done;
    seq.sampling=*sampling;
    seq.rng=sampling->seed<0 ? (unsigned)time(NULL) : (unsigned)sampling->seed;
    seq.pos=0;
    seq.pending=0;
    seq.cap=t.count+limit-1;
    seq.kv=malloc((long)seq.cap*2*GPT_LAYERS*KV*sizeof(float));
    seq.scores=malloc(seq.cap*sizeof(float));
    result=-2;
    if (!seq.kv || !seq.scores) goto done;
    for (int i=0;i<t.count;i++) if (forward(t.ids[i])) goto done;
    if (!predict()) result=t.count;
done:
    q_tokens_free(&t);
    if (result<0) gpt_end();
    return result;
}

int gpt_next(const char **piece) {
    if (seq.pending && (forward(seq.next) || predict())) return -1;
    int id=seq.next;
    if (id>=199998) return 0;
    *piece=q_piece(id);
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
    int generated=0,bad=0;
    while (generated<limit) {
        const char *piece;
        int rc=gpt_next(&piece);
        if (!rc) break;
        if (rc<0 || fputs(piece,stdout)<0 || fflush(stdout)) { bad=1; break; }
        generated++;
    }
    gpt_end();
    linear_close();
    gpt_close(&weights);
    report_rate("GPT-OSS including prompt",start,generated);
    return bad || putchar('\n')==EOF;
}
