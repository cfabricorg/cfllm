// Gemma 4 31B. Local layers use a rolling KV cache and every sixth layer
// attends to all prior positions. Both use absolute positions for RoPE.
#include "gemma4.h"
#include "../kernels/g4-metal.h"
#include "g4chat.h"
#include "g4profile.h"
#include "../train/g4learn.h"
#include "../train/g4adapt.h"
#include "g4assistant.h"
#include "qwen4.h"
#include "../config.h"
#include "../kernels/dense.h"
#include "../kernels/g4cuda.h"
#include "../kernels/linear.h"
#include "../kernels/ggml.h"
#include "../kernels/ggdot.h"
#include "../timing.h"
#include "../prediction.h"
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

extern float cf_dot(const float *,const float *,int);

typedef struct {
    int pos,cap,best,pending;
    int *prompt,count,earliest;
    int assistant,draft_width,slow_drafts,trace,lookup;
    int ready[G4_BATCH],cursor,available,remaining,backoff;
    Sampling sampling;
    unsigned rng;
    G4Cuda *gpu;
    const G4Metal *metal;
    G4Profile *profile;
    G4Learn *learn;
    CfCopyDraft copy;
    G4Adapter *adapter;
    int emitted,learn_delay,verified_first;
    Linear linear;
    GgScratch gemm;
    unsigned long mirror[G4_LAYERS];
    float *cache;
    // CPU prefill uses a larger tile than GPU/Metal, so its per-row
    // activation scratch is heap-allocated at the device's tile size.
    int cpu,tile_cap,wide_cap;
    float *x,*h,*q,*a,*gate,*up,*local,*global,ones[512];
    float *scores,logits[G4_VOCAB];
} State;

typedef struct {
    const G4Matrix *w;
    const float *x;
    float *y;
    int n;
} Projection;

static void rows(void *arg,int lane,int lanes) {
    Projection *p=arg;
    const G4Matrix *w=p->w;
    float row[G4_FF];
    for (int i=w->rows*lane/lanes;i<w->rows*(lane+1)/lanes;i++) {
        const unsigned char *src=w->data+(long)i*w->stride;
        if (gg_dot_supported(w->type,w->cols)) {
            // Fused dequantize-and-dot: each packed row is read once
            // for the whole tile (grouped by eight activations where
            // AVX-512 is available), instead of scalar unpack + dot.
            for (int r0=0;r0<p->n;) {
                if (p->n-r0>=8) {
                    float dots[8];
                    gg_dot8(src,w->type,p->x+r0*w->cols,w->cols,dots);
                    for (int t=0;t<8;t++) p->y[(r0+t)*w->rows+i]=dots[t];
                    r0+=8;
                } else if (p->n-r0>=4) {
                    float dots[4];
                    gg_dot4(src,w->type,p->x+r0*w->cols,w->cols,dots);
                    for (int t=0;t<4;t++) p->y[(r0+t)*w->rows+i]=dots[t];
                    r0+=4;
                } else {
                    p->y[r0*w->rows+i]=gg_dot(src,w->type,p->x+r0*w->cols,w->cols);
                    r0++;
                }
            }
            continue;
        }
        const float *weights=(const float *)src;
        if (w->type!=GG_F32) {
            gg_unpack(src,w->type,row,w->cols);
            weights=row;
        }
        for (int r=0;r<p->n;r++) p->y[r*w->rows+i]=gg_f32_dot(p->x+r*w->cols,weights,w->cols);
    }
}

static int project(State *s,const G4Matrix *w,const float *x,float *y,int n) {
    if (s->linear) return s->linear(w->type,w->data,NULL,1,w->rows,w->cols,x,y,n);
    // A tile of activations can share one expansion of each packed row.
    // The GEMM splits the work by output row over the same lane pool.
    if (n>=8 && gg_gemm_supported(w->type,w->cols)) {
        GgGemm g;
        if (gg_gemm_begin(&g,&s->gemm,w->type,w->data,w->stride,w->rows,w->cols,x,n,y)) {
            if (g.Yt) q_parallel(gg_gemm_pack_rows,&g);
            q_parallel(gg_gemm_rows,&g);
            if (g.Yt) q_parallel(gg_gemm_scatter_rows,&g);
            gg_gemm_end(&g);
            return 0;
        }
    }
    Projection p={w,x,y,n};
    q_parallel(rows,&p);
    return 0;
}

typedef struct {
    const float *x,*w;
    float *out;
    int n;
} NormRows;

static void norm_rows_g4(void *arg,int lane,int lanes) {
    NormRows *j=arg;
    for (int i=j->n*lane/lanes;i<j->n*(lane+1)/lanes;i++)
        cf_rms_row(j->x+i*G4_D,j->w,j->out+i*G4_D,G4_D,1e-6f);
}

static void normalize(const float *x,const float *w,float *out,int n) {
    if (n>=8) {
        NormRows j={x,w,out,n};
        q_parallel(norm_rows_g4,&j);
        return;
    }
    for (int i=0;i<n;i++) cf_rms_row(x+i*G4_D,w,out+i*G4_D,G4_D,1e-6f);
}

static void angles(float *out,int width,int pos,float base,const float *freq) {
    for (int j=0;j<width/2;j++) {
        double phase=pos*pow(base,-2.0*j/width);
        if (freq) phase/=freq[j];
        out[j]=cos(phase);
        out[j+width/2]=sin(phase);
    }
}

typedef struct {
    const G4Layer *b;
    State *s;
    const float *keys,*values;
    int n;
} Attention;

static void attend(void *arg,int lane,int lanes) {
    Attention *a=arg;
    int width=a->b->width,stride=a->b->kv;
    int group=G4_HEADS/(stride/width);
    State *s=a->s;
    for (int i=lane;i<a->n*G4_HEADS;i+=lanes) {
        int offset=(i%G4_HEADS)/group*width;
        int end=s->pos+i/G4_HEADS+1;
        int first=width==256 && end>G4_WINDOW ? end-G4_WINDOW : 0;
        gg_attend_f32(s->q+i*width,a->keys+offset,a->values+offset,
                      s->scores+lane*s->cap,s->a+i*width,end-first,width,stride,
                      first,width==256 ? G4_RING : s->cap);
    }
}

static int layer(State *s,const G4Layer *b,float *keys,float *values,int n,int index) {
    normalize(s->x,b->input,s->h,n);
    int slot=g4_slot(b,s->pos);
    float *k=keys+slot*b->kv,*v=values+slot*b->kv;
    if (project(s,&b->q,s->h,s->q,n)) return 1;
    if (project(s,&b->k,s->h,k,n)) return 1;
    if (b->v.data) {
        if (project(s,&b->v,s->h,v,n)) return 1;
    }
    // Global V shares the raw K projection, before K normalization and RoPE.
    else memcpy(v,k,n*b->kv*sizeof(float));
    int width=b->width;
    for (int r=0;r<n;r++) {
        const float *angle=(width==256 ? s->local : s->global)+r*width;
        for (int j=0;j<G4_HEADS;j++) {
            float *q=s->q+(r*G4_HEADS+j)*width;
            cf_rms_row(q,b->qnorm,q,width,1e-6f);
            cf_rotate_halves(q,angle,width/2);
        }
        for (int j=0;j<b->kv;j+=width) {
            int o=r*b->kv+j;
            cf_rms_row(k+o,b->knorm,k+o,width,1e-6f);
            cf_rms_row(v+o,s->ones,v+o,width,1e-6f);
            cf_rotate_halves(k+o,angle,width/2);
        }
    }
    Attention a={b,s,keys,values,n};
    int handled=s->linear ? linear_wide(s->mirror+index,index,s->cap,b->kv,s->pos,n,
                                        s->q,keys,values,NULL,s->a) : 0;
    if (handled<0) return 1;
    if (!handled) q_parallel(attend,&a);
    if (project(s,&b->o,s->a,s->h,n)) return 1;
    normalize(s->h,b->post,s->h,n);
    for (int i=0;i<n*G4_D;i++) s->x[i]+=s->h[i];
    int fused=0;
    if (s->linear && !s->profile) {
        LinearWeight weights[]={{b->gate.type,b->gate.data,NULL,1},
                                {b->up.type,b->up.data,NULL,1},
                                {b->down.type,b->down.data,NULL,1}};
        fused=linear_ffn(weights,G4_D,b->gate.rows,n,s->x,b->ffn,0,1e-6f,1,s->h);
        if (fused<0) return 1;
    }
    if (!fused) {
        normalize(s->x,b->ffn,s->h,n);
        if (project(s,&b->gate,s->h,s->gate,n)) return 1;
        if (project(s,&b->up,s->h,s->up,n)) return 1;
        cf_geglu(s->gate,s->up,n*b->gate.rows);
        if (project(s,&b->down,s->gate,s->h,n)) return 1;
    }
    normalize(s->h,b->out,s->h,n);
    for (int i=0;i<n*G4_D;i++) s->x[i]=(s->x[i]+s->h[i])*b->scale[0];
    return 0;
}

static int read_row(const G4Matrix *w,int id,float *x) {
    if (id<0 || id>=G4_VOCAB) return 1;
    const unsigned char *src=w->data+(long)id*w->stride;
    if (w->type==GG_F32) memcpy(x,src,G4_D*sizeof(float));
    else if (gg_unpack(src,w->type,x,G4_D)) return 1;
    return 0;
}

static int embedding(const G4Matrix *w,int id,float *x) {
    if (read_row(w,id,x)) return 1;
    float scale=sqrtf(G4_D);
    for (int i=0;i<G4_D;i++) x[i]*=scale;
    return 0;
}

int g4_inputs(const G4Model *m,const int *ids,int pos,int n,float *x,float *local,float *global) {
    for (int r=0;r<n;r++) {
        if (embedding(&m->embed,ids[r],x+r*G4_D)) return 1;
        angles(local+256*r,256,pos+r,10000,NULL);
        angles(global+512*r,512,pos+r,1000000,m->freq);
    }
    return 0;
}

// Use the original target soft cap and draw exactly one token per
// accepted position, including the first correction or final bonus.
static int draw_target(State *s,float *row) {
    for (int i=0;i<G4_VOCAB;i++) {
        if (!isfinite(row[i])) return -1;
        if (s->sampling.temperature>0 && s->sampling.top_k!=1) row[i]=30*tanhf(row[i]/30);
    }
    return sample_row(&s->sampling,&s->rng,row,G4_VOCAB,NULL,NULL);
}

static int greedy_target(const float *row) {
    int best=0;
    for (int i=0;i<G4_VOCAB;i++) {
        if (!isfinite(row[i])) return -1;
        if (row[i]>row[best]) best=i;
    }
    return best;
}

static int forward(const G4Model *m,State *s,const int *ids,int n,int *best,int outputs) {
    if (n<1 || n>s->cap-s->pos || n>s->wide_cap ||
        (n>s->tile_cap && (!cuda_g4_uses_mma(s->gpu) || s->profile))) return 1;
    const G4Matrix *w=&m->embed;
    if (g4_inputs(m,ids,s->pos,n,s->x,s->local,s->global)) return 1;
    int sample=best && (output_allowed || (s->sampling.temperature>0 && s->sampling.top_k!=1));
    float *scores=s->logits;
    if (s->metal) {
        if (s->metal->forward(m,s->pos,n,s->x,s->local,s->global,outputs,best,sample ? &scores : NULL)) return 1;
    } else if (s->gpu) {
        if (cuda_g4_forward(s->gpu,s->pos,n,s->x,s->local,s->global,best,sample ? &scores : NULL,outputs)) return 1;
    } else {
        float *kv=s->cache;
        for (int i=0;i<G4_LAYERS;i++) {
            const G4Layer *b=m->layers+i;
            long span=g4_span(b,s->cap);
            if (layer(s,b,kv,kv+span,n,i)) return 1;
            if (s->profile) {
                for (int r=0;r<n;r++) for (int j=0;j<b->gate.rows;j++) {
                    float v=s->gate[r*b->gate.rows+j];
                    s->profile->energy[i][j]+=v*v;
                }
            }
            kv+=2*span;
        }
        // Share the layer work, but stop reading the tied head on a miss.
        for (int r=0;r<outputs;r++) {
            normalize(s->x+(n-outputs+r)*G4_D,m->norm,s->h,1);
            for (int i=0;i<G4_D;i++) if (!isfinite(s->h[i])) return 1;
            if (s->linear && !sample) {
                if (linear_greedy(w->type,w->data,w->rows,w->cols,s->h,best+r)) return 1;
            } else {
                if (project(s,&m->embed,s->h,s->logits,1)) return 1;
                best[r]=sample ? draw_target(s,s->logits) : greedy_target(s->logits);
                if (best[r]<0) return 1;
            }
            if (r+1<outputs && best[r]!=ids[n-outputs+r+1]) break;
        }
    }
    if (sample && (s->metal || s->gpu)) {
        for (int r=0;r<outputs;r++) {
            float *row=scores+r*G4_VOCAB;
            best[r]=draw_target(s,row);
            if (best[r]<0) return 1;
            if (r+1<outputs && best[r]!=ids[n-outputs+r+1]) break;
        }
    }
    if (s->profile) {
        s->profile->rows+=n;
        for (int r=0;r<n;r++) s->profile->tokens[ids[r]]++;
    }
    s->pos+=n;
    // Once local K/V wraps, an earlier prefix may no longer have its
    // complete prior window. Keep this bound across successive rewinds.
    int first=s->pos-G4_RING+G4_WINDOW;
    if (first>s->earliest) s->earliest=first;
    return 0;
}

static int tensor_cores=-1;
static const char *learn_path,*learn_examples;
void g4_set_learn(const char *path,const char *examples) {
    learn_path=path;
    learn_examples=examples;
}

static const char *assistant_path;
static int assistant_required;
void g4_set_assistant(const char *path,int required) {
    assistant_path=path;
    assistant_required=required;
}

void g4_set_tensor_cores(int enabled) { tensor_cores=enabled; }

static int prepare(const G4Model *m,State *s,int cap,int device) {
    const char *trace=getenv("CFLLM_G4_TRACE");
    s->trace=cf_draft_trace() || (trace && !strcmp(trace,"1"));
    s->lookup=cf_draft_enabled();
    s->cap=cap;
    s->cpu=device==DEVICE_CPU;
    s->tile_cap=s->cpu ? G4_CPU_TILE : G4_TILE;
    s->wide_cap=s->cpu ? G4_CPU_TILE : G4_WIDE;
    s->prompt=malloc((cap+1)*sizeof(int));
    s->x=malloc((size_t)s->wide_cap*G4_D*sizeof(float));
    s->h=malloc((size_t)s->tile_cap*G4_D*sizeof(float));
    s->q=malloc((size_t)s->tile_cap*G4_HEADS*512*sizeof(float));
    s->a=malloc((size_t)s->tile_cap*G4_HEADS*512*sizeof(float));
    s->gate=malloc((size_t)s->tile_cap*G4_FF*sizeof(float));
    s->up=malloc((size_t)s->tile_cap*G4_FF*sizeof(float));
    s->local=malloc((size_t)s->wide_cap*256*sizeof(float));
    s->global=malloc((size_t)s->wide_cap*512*sizeof(float));
    if (!s->prompt || !s->x || !s->h || !s->q || !s->a || !s->gate || !s->up ||
        !s->local || !s->global) return 1;
    if (device==DEVICE_CUDA) {
        int rc=m->staged ? CUDA_NEEDS_STAGING : cuda_g4_open(m,s->cap,tensor_cores,&s->gpu);
        if (rc==CUDA_NEEDS_STAGING) {
            if (!quiet) fprintf(stderr,"Gemma 4 CUDA: staged GGUF projections, CPU attention\n");
        } else if (rc) return 1;
        if (tensor_cores==1 && !cuda_g4_uses_mma(s->gpu)) {
            fprintf(stderr,"Gemma Tensor Cores require full Q4_K/Q6_K CUDA on SM 80 or newer\n");
            return 1;
        }
        if (assistant_path) {
            s->assistant=cuda_g4_uses_mma(s->gpu) && !g4_load_assistant(s->gpu,assistant_path);
            if (!s->assistant && assistant_required) {
                fprintf(stderr,"Cannot load the Gemma 4 31B CUDA assistant from %s\n",assistant_path);
                return 1;
            }
            if (!quiet) fprintf(stderr,"Gemma 4 MTP assistant %s\n",
                                s->assistant ? "ready" : "unavailable, continuing without it");
        }
        if (s->gpu && !quiet)
            fprintf(stderr,"Gemma 4 CUDA: 60 GPU layers, %s prefill, FP32 single-token decode%s\n",
                    cuda_g4_uses_mma(s->gpu) ? "FP16 Tensor Core / FP32 accumulation" : "FP32",
                    s->lookup ? ", prompt lookup" : "");
    }
    if (device==DEVICE_METAL) {
        static void *lib;
        if (!lib) lib=dlopen("build/flash-metal.dylib",RTLD_NOW);
        const G4Metal *(*open_metal)(const G4Model *,int)=lib ? dlsym(lib,"g4_metal_open_v2") : NULL;
        if (!open_metal || !(s->metal=open_metal(m,cap))) {
            fprintf(stderr,"Gemma Metal requires the Metal plugin and Q4_K/Q6_K weights\n");
            return 1;
        }
        if (assistant_path) {
            s->assistant=!g4_read_assistant(s->metal->assistant(),assistant_path);
            if (!s->assistant) {
                fprintf(stderr,"Cannot load the Gemma 4 Metal assistant from %s\n",assistant_path);
                return 1;
            }
            if (!quiet) fprintf(stderr,"Gemma 4 Metal MTP assistant ready\n");
        }
    } else if (!s->gpu) {
        if (device!=DEVICE_CPU && !(s->linear=linear_open(device,0))) return 1;
        long cpus=sysconf(_SC_NPROCESSORS_ONLN);
        q_threads(cpus>16 ? 16 : cpus>0 ? cpus : 1);
        long size=0;
        for (int i=0;i<G4_LAYERS;i++) size+=g4_span(m->layers+i,s->cap);
        s->cache=malloc(2*size*sizeof(float));
        s->scores=malloc(16*s->cap*sizeof(float));
        if (!s->cache || !s->scores) return 1;
        for (int i=0;i<512;i++) s->ones[i]=1;
    }
    const char *adapt=getenv("CFLLM_G4_ADAPT");
    if (adapt && !strcmp(adapt,"1")) {
        if (s->assistant && s->gpu) {
            s->adapter=calloc(1,sizeof(*s->adapter));
            if (!s->adapter) return 1;
        } else if (!quiet) fprintf(stderr,"Skipping online adapter without Gemma CUDA assistant\n");
    }
    const char *learn=learn_path ? learn_path : getenv("CFLLM_G4_LEARN");
    int online=learn && *learn;
    if (online || learn_examples) {
        s->learn=g4_learn_open(m,online ? learn : ":memory:");
        if (!s->learn || (learn_examples &&
            g4_learn_import(s->learn,m->tokenizer,learn_examples,online))) return 1;
        if (online && strcmp(learn,":memory:"))
            fprintf(stderr,"Gemma learning enabled. Private prompt and reply tokens will be stored in %s\n",learn);
    }
    const char *profile=getenv("CFLLM_G4_PROFILE");
    if (profile && *profile) {
        if (s->metal) {
            fprintf(stderr,"Gemma activation profiling requires CPU, CUDA or HIP\n");
            return 1;
        }
        s->profile=g4_profile_read(m,profile,1);
        if (!s->profile || (s->gpu && cuda_g4_profile(s->gpu,s->profile->energy[0]))) return 1;
    }
    return 0;
}

static void release(State *s) {
    if (!s) return;
    gg_gemm_release(&s->gemm);
    if (s->metal) s->metal->close();
    if (s->linear) linear_close();
    g4_profile_free(s->profile);
    g4_learn_close(s->learn);
    free(s->adapter);
    cuda_g4_close(s->gpu);
    free(s->prompt);
    free(s->scores);
    free(s->cache);
    free(s->x); free(s->h); free(s->q); free(s->a);
    free(s->gate); free(s->up); free(s->local); free(s->global);
    free(s);
}

static int code_part(const void *tokenizer,int id) {
    char text[G4_PIECE];
    return id>=107 && g4_piece(tokenizer,id,text)>0 ? cf_code_part(text) : 0;
}

// In a quoted Gemma argument a word does not include the space that
// often precedes it in a sentence. Only the template supplies control IDs.
static int literal(const void *tokenizer,const int *ids,int n,int *out,int capacity,int lower) {
    char text[CF_LEARN_ROWS*G4_PIECE];
    int used=0;
    for (int i=0;i<n;i++) {
        if (ids[i]<107 || used>sizeof(text)-G4_PIECE) return 0;
        int len=g4_piece(tokenizer,ids[i],text+used);
        if (len<=0) return 0;
        used+=len;
    }
    if (lower) for (int i=0;i<used;i++)
        if (text[i]>='A' && text[i]<='Z') text[i]+='a'-'A';
    int skip=text[0]==' ';
    return g4_text(tokenizer,text+skip,used-skip,out,capacity);
}

static int learned_draft(State *s,int n,int room) {
    int count=cf_copy_extend(&s->copy,s->prompt,n,s->prompt+n,room);
    if (count) return cf_g4_rows(s->prompt+n-1,count,room+1,G4_VOCAB)-1;
    return g4_learn_draft(s->learn,s->prompt,n,room);
}

static int predict_text(const void *tok,const char *text,int *ids,int cap) {
    return g4_text(tok,text,strlen(text),ids,cap);
}

static int prefill(const G4Model *m,State *s,const int *ids,int n,int limit,int *cached,const Json *chat) {
    // All MMA prompts can resume inside a tile. Keep at least two rows
    // for the original projection arithmetic, even without learned drafts.
    int wide=cuda_g4_uses_mma(s->gpu) && !s->profile;
    int joint=wide && !output_allowed && limit>3 && s->learn && s->lookup &&
              !s->sampling.guide && (!s->sampling.temperature || s->sampling.top_k==1);
    int reuse=0;
    while (reuse<s->count && reuse<n-1 && ids[reuse]==s->prompt[reuse]) reuse++;
    // A one-row tail used the FP32 decoder. Its first prediction is
    // valid only for the identical live prefix and a completed greedy
    // turn. Require enough learned rows for the next forward pass so
    // the assistant can never consume a stale hidden state.
    int first=s->verified_first;
    s->verified_first=0;
    if (joint && first && n%G4_TILE==1 && n==s->count && n>=s->earliest &&
        reuse==n-1 && ids[n-1]==s->prompt[n-1] && limit>=5 && s->cap-n>=4 &&
        g4_learn_draft(s->learn,s->prompt,n+1,3)==3) {
        reuse=n;
        s->best=first;
    } else if (wide) reuse=cf_g4_prefix(reuse,s->count,n,G4_TILE,G4_WINDOW);
    // Metal stores independent KV rows even for partial tiles. Replay
    // the final token for fresh logits and keep the live common prefix.
    else if (!s->metal) reuse-=reuse%s->tile_cap;
    if (reuse<s->earliest) reuse=0;
    if (!reuse) s->earliest=0;
    if (cached) *cached=reuse;
    memcpy(s->prompt,ids,n*sizeof(int));
    s->count=0;
    s->pos=reuse;
    s->pending=0;
    s->remaining=limit;
    s->emitted=s->learn_delay=0;
    if (s->trace) {
        fprintf(stderr,"Gemma decode begin\n");
        if (reuse==n) fprintf(stderr,"Gemma reused FP32 prompt prediction\n");
    }
    s->copy.count=0;
    if (joint) {
        CfToolFormat tool={G4_CALL,G4_END_CALL,literal,m->tokenizer,code_part};
        cf_tool_copy(&s->copy,g4_learn_examples(s->learn),ids,n,&tool,s->trace);
    }
    if (chat && s->learn && s->lookup && !s->profile && !output_allowed &&
        !s->sampling.guide && (!s->sampling.temperature || s->sampling.top_k==1))
        cf_predict_text(&s->copy,n,chat,NULL,predict_text,m->tokenizer,s->trace);
    s->draft_width=8;
    s->slow_drafts=0;
    s->available=s->cursor=s->backoff=0;
    while (s->pos<n) {
        int count=n-s->pos;
        // Preserve the usual FP32 tail when there is one. Otherwise
        // fit as much of the changed prompt as possible in this batch.
        if (wide && (count>G4_BATCH || n%G4_TILE==1 ||
                     s->pos/G4_WINDOW!=(n-1)/G4_WINDOW))
            count=cf_g4_batch(s->pos,count,G4_TILE,G4_WINDOW);
        else if (s->metal && count>G4_METAL_TILE) count=G4_METAL_TILE;
        else if (!wide && count>s->tile_cap) count=s->tile_cap;
        int contiguous=G4_RING-s->pos%G4_RING;
        if (count>contiguous) count=contiguous;
        int last=s->pos+count==n;
        int predict=last && limit>0;
        // A final prompt batch can also verify the start of a long call.
        // Keep single-row FP32 prompts, sampling and calibration unchanged.
        int extra=0;
        if (joint && last && count>1) {
            int room=G4_WIDE-count;
            if (room>=G4_BATCH) room=G4_BATCH-1;
            if (room>contiguous-count) room=contiguous-count;
            if (room>limit-1) room=limit-1;
            if (room>s->cap-n) room=s->cap-n;
            if (room>=3) {
                int draft=learned_draft(s,n,room);
                if (draft>=3) extra=draft;
            }
        }
        int *best=extra ? s->ready : predict ? &s->best : NULL;
        if (forward(m,s,s->prompt+s->pos,count+extra,best,predict+extra)) return 1;
        if (extra) {
            // The first unmatched target is a prediction, never a KV row.
            s->available=cf_verified_rows(s->prompt+n,s->ready,extra+1,1,106);
            bench_verify(bench_stats,extra,extra+1,s->available,0);
            s->pos=n+s->available-1;
            s->cursor=1;
            s->best=s->ready[0];
            if (s->available<=2) s->learn_delay=4;
            if (s->trace) fprintf(stderr,"Gemma prefill source=learned proposed=%d matched=%d\n",
                                  extra,s->available-1);
        }
        // A zero limit leaves the normalized final state for selected logits.
        if (last && !limit) {
            float *row=s->x+(count-1)*G4_D;
            if (s->gpu && cuda_g4_hidden(s->gpu,count,row)) return 1;
            normalize(row,m->norm,s->h,1);
        }
    }
    s->count=n;
    return 0;
}

// Keep the target position and KV fixed. The first guess starts from
// the last accepted target row. Later guesses use the assistant's
// recurrent state in row one until Gemma verifies the whole tile.
static int propose(const G4Model *m,State *s,int *ids,int room,G4Adapter *adapter) {
    int width=room<s->draft_width ? room : s->draft_width;
    int hidden=s->available ? s->available-1 : 0;
    angles(s->local,256,s->pos,10000,NULL);
    angles(s->global,512,s->pos,1000000,m->freq);
    for (int i=1;i<width;i++) {
        G4Prediction *p=adapter ? &adapter->pending[i-1] : NULL;
        if (embedding(&m->embed,ids[i-1],s->x)) return -1;
        if (s->metal) {
            // Negative row selects the previous assistant projection.
            if (s->metal->guess(s->pos,i==1 ? hidden : -1,s->x,s->local,s->global,ids+i)) return -1;
        } else if (cuda_g4_guess(s->gpu,s->pos,hidden,s->x,s->local,s->global,ids+i,p)) return -1;
        if (p && (ids[i]=g4_adapt_predict(adapter,p))<0) return -1;
        if (ids[i]<=1 || ids[i]==50 || ids[i]==106) return i;
        hidden=1;
    }
    return width;
}

static void adapt(State *s,const int *ids,int rows) {
    // Only the first miss has a valid teacher label. All later
    // proposals used a prefix that the teacher rejected.
    int last=s->available-1,updated=0;
    if (s->available<rows)
        updated=g4_adapt_update(s->adapter,s->adapter->pending+last,ids[last+1],s->ready[last]);
    if (s->trace) {
        int gained=0,lost=0;
        for (int i=0;i<s->available && i<rows-1;i++) {
            int base=s->adapter->pending[i].base;
            gained+=base!=s->ready[i] && ids[i+1]==s->ready[i];
            lost+=base==s->ready[i] && ids[i+1]!=s->ready[i];
        }
        fprintf(stderr,"Gemma adapter updated=%d gained=%d lost=%d\n",updated,gained,lost);
    }
}

static int next_token(const G4Model *m,State *s) {
    if (s->remaining<=0) return 0;
    if (s->pending && s->cursor==s->available) {
        int start=s->pos;
        if (start>=s->cap) return -1;
        int *ids=s->prompt+start;
        ids[0]=s->best;
        double before=s->trace ? seconds() : 0;
        int rows=1,mtp=0,learned=0;
        int room=G4_RING-start%G4_RING;
        int wide=!output_allowed && s->lookup && s->learn && !s->profile && cuda_g4_uses_mma(s->gpu) &&
                 !s->sampling.guide && (!s->sampling.temperature || s->sampling.top_k==1);
        int batch=wide ? G4_BATCH : G4_TILE;
        if (room>batch) room=batch;
        if (room>s->remaining) room=s->remaining;
        if (room>s->cap-start) room=s->cap-start;
        int sample=output_allowed || (s->sampling.temperature>0 && s->sampling.top_k!=1);
        if (sample && room>G4_SAMPLE_ROWS) room=G4_SAMPLE_ROWS;
        // The history ends at the committed token, even after a partial
        // match. Sampling draws from the target for either proposal source.
        int delayed=s->backoff>0;
        if (delayed) s->backoff--;
        if (room>1 && s->lookup && !s->sampling.guide) {
            if (!cuda_g4_uses_mma(s->gpu) && room>4) room=4;
            if (!delayed && s->learn_delay) s->learn_delay--;
            else if (!delayed && s->learn) {
                int n=learned_draft(s,start+1,room-1);
                if (n>=3 || n==room-1) { rows=n+1; learned=1; }
            }
            if (!learned) {
                // A verified edit can rejoin the source during backoff.
                // Keep the full batch only for a consistent continuation.
                int guesses=s->learn && !sample ?
                    cf_source_draft(s->prompt,s->count,start+1,ids+1,room-1) : 0;
                if (!guesses && !delayed) {
                    if (room>G4_TILE) room=G4_TILE;
                    guesses=gpt_draft(s->prompt,start+1,ids+1,room-1);
                }
                if (guesses==1 && room>2 && !cuda_g4_uses_mma(s->gpu)) guesses=0;
                rows=cf_g4_rows(ids,guesses,room,G4_VOCAB);
            }
            if (!delayed && !learned && s->assistant && rows<4) {
                if (room>G4_TILE) room=G4_TILE;
                rows=propose(m,s,ids,room,sample ? NULL : s->adapter);
                if (rows<0) { s->count=0; return -1; }
                mtp=1;
            }
        }
        double verify=s->trace ? seconds() : 0;
        if (forward(m,s,ids,rows,s->ready,rows)) {
            s->count=0;
            return -1;
        }
        // Only matched inputs have valid K/V. Emit the target's first
        // correction (or the bonus token) as the next unconsumed anchor.
        s->available=cf_verified_rows(ids+1,s->ready,rows,1,106);
        bench_verify(bench_stats,rows-1,rows,s->available,0);
        if (s->trace)
            fprintf(stderr,"Gemma decode source=%s proposed=%d matched=%d draft_ms=%.3f target_ms=%.3f\n",
                    learned ? "learned" : mtp ? "mtp" : rows>1 ? "lookup" : "single",rows-1,s->available-1,
                    (verify-before)*1000,(seconds()-verify)*1000);
        s->pos=start+s->available;
        s->cursor=0;
        if (learned) {
            if (s->available<=2) s->learn_delay=4;
        } else if (mtp && s->metal) {
            // A four-row Metal verification costs just over two single
            // steps. Tolerate an isolated miss before pausing the assistant.
            if (rows<4 || s->available>2) s->slow_drafts=0;
            else if (++s->slow_drafts==2) {
                s->backoff=8;
                s->slow_drafts=0;
            }
        } else if (mtp) {
            if (s->adapter && !sample) adapt(s,ids,rows);
            s->draft_width=cf_g4_window(s->draft_width,rows,s->available);
            if (!s->draft_width) { s->backoff=4; s->draft_width=8; }
        } else if (rows>1 && s->available==1) s->backoff=4;
    }
    if (s->pending) s->best=s->ready[s->cursor++];
    s->remaining--;
    if (s->best==1 || s->best==106 || s->best==50) return 0;
    // Record only the token delivered by the target. The last bonus
    // prediction may be one position beyond the allocated KV cache.
    if (s->learn) s->prompt[s->count+s->emitted++]=s->best;
    s->pending=1;
    return 1;
}

static G4Model model;
static State *worker;

static int save_profile(State *s) {
    if (!s->profile) return 0;
    if ((s->gpu && cuda_g4_profile(s->gpu,s->profile->energy[0])) || g4_profile_store(s->profile)) {
        fprintf(stderr,"Cannot save Gemma activity profile\n");
        return 1;
    }
    return 0;
}

int g4_learn_finish(void) {
    State *s=worker;
    if (!s || !s->learn) return 0;
    if (g4_learn_save(s->learn,s->prompt,s->count,s->emitted)) {
        fprintf(stderr,"Cannot save Gemma learning data\n");
        return 1;
    }
    if (s->emitted && !s->sampling.guide && (!s->sampling.temperature || s->sampling.top_k==1))
        s->verified_first=s->prompt[s->count];
    return 0;
}

void g4_profile_flush(void) {
    if (worker) save_profile(worker);
}

int g4_start(const char *path,int device,int cap) {
    if (g4_open(&model,path)) return 1;
    worker=calloc(1,sizeof(*worker));
    if (!worker || prepare(&model,worker,cap,device)) {
        release(worker);
        g4_close(&model);
        return 1;
    }
    if (!quiet) fprintf(stderr,"Gemma 4 31B on %s, %d tokens\n",
                        worker->metal ? "Metal" : worker->gpu ? "CUDA" : device==DEVICE_CUDA ? "staged CUDA" : device==DEVICE_HIP ? "CPU+HIP" : "CPU",cap);
    return 0;
}

int g4_decision(const char *prompt,int choices,float *logits) {
    if (!worker || choices<2 || choices>26) return -1;
    int *ids=malloc(G4_CONTEXT*sizeof(int));
    if (!ids) return -2;
    int n=g4_prompt(model.tokenizer,prompt,ids);
    if (n<1 || n>worker->cap) n=-1;
    else if (prefill(&model,worker,ids,n,0,NULL,NULL)) n=-2;
    free(ids);
    if (n<0) return n;
    // The tied head needs only these rows. Skip the full vocabulary
    // projection, sampling and draft verification for classification.
    float row[G4_D];
    for (int i=0;i<choices;i++) {
        char code='A'+i;
        int id;
        if (g4_text(model.tokenizer,&code,1,&id,1)!=1 || read_row(&model.embed,id,row)) return -2;
        float score=cf_dot(worker->h,row,G4_D);
        if (!isfinite(score)) return -2;
        logits[i]=30*tanhf(score/30);
    }
    return n;
}

int g4_begin_chat(G4Chat *chat,const char *json,int limit) {
    chat->cap=worker->cap;
    if (g4_chat_prompt(chat,model.tokenizer,json)) return -1;
    if (limit<1 || limit>worker->cap-chat->n+1) return -3;
    worker->sampling=chat->sampling;
    worker->rng=chat->sampling.seed<0 ? (unsigned)time(NULL) : (unsigned)chat->sampling.seed;
    if (prefill(&model,worker,chat->ids,chat->n,limit,&chat->cached,&chat->j)) return -2;
    chat->verified=worker->available;
    return chat->n;
}

int g4_begin(const char *json,int limit) {
    G4Chat chat={0};
    int result=g4_begin_chat(&chat,json,limit);
    g4_chat_free(&chat);
    return result;
}

int g4_next_id(void) {
    int rc=next_token(&model,worker);
    if (rc<=0) return rc;
    return worker->best>0 ? worker->best : -1;
}

static int generate(const G4Model *m,State *s,const int *ids,int n,int limit,int device) {
    if (prepare(m,s,n+limit-1,device)) return 1;
    double start=seconds();
    int cached=0;
    if (prefill(m,s,ids,n,limit,&cached,NULL)) return 1;
    int verified=s->available;
    double first=seconds();
    int generated=0;
    while (generated<limit) {
        int rc=next_token(m,s);
        if (!rc) break;
        if (rc<0 || g4_write(m->tokenizer,s->best,stdout) || fflush(stdout)) return 1;
        generated++;
    }
    if (putchar('\n')==EOF || fflush(stdout)) return 1;
    bench_verified(n,cached,generated,verified,start,first,seconds());
    report_rate(s->metal ? "Gemma 4 Metal including prompt" : s->gpu ? "Gemma 4 CUDA including prompt" :
                device==DEVICE_CUDA ? "Gemma 4 staged CUDA including prompt" :
                s->linear ? "Gemma 4 GPU projections including prompt" : "Gemma 4 CPU including prompt",start,generated);
    int bad=g4_learn_save(s->learn,s->prompt,s->count,s->emitted);
    return save_profile(s) || bad;
}

int g4_run(const char *path,const char *prompt,int limit,int device,int cap) {
    const char *name=device==DEVICE_METAL ? "Metal" : device==DEVICE_CUDA ? "CUDA" : device==DEVICE_HIP ? "CPU+HIP" : "CPU";
    if (limit<1 || limit>cap) {
        fprintf(stderr,"Gemma 4 %s context limit is %d tokens\n",name,cap);
        return 1;
    }
    G4Model m;
    if (g4_open(&m,path)) return 1;
    int *ids=malloc(G4_CONTEXT*sizeof(int));
    int n=ids ? g4_prompt(m.tokenizer,prompt,ids) : -1;
    int bad=n<1 || n>cap-limit+1;
    if (bad) fprintf(stderr,"Invalid Gemma 4 prompt or context limit exceeded (%d tokens)\n",cap);
    else {
        if (!quiet) fprintf(stderr,"Gemma 4 31B on %s, %d prompt tokens\n",name,n);
        State *s=calloc(1,sizeof(*s));
        bad=!s || generate(&m,s,ids,n,limit,device);
        if (bad) fprintf(stderr,"Gemma 4 %s generation failed\n",name);
        release(s);
    }
    free(ids);
    g4_close(&m);
    return bad;
}
