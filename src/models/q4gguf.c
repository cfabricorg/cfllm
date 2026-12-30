// Qwen4-35B-A3B GGUF adapter for the native text decoder.
#include "q4gguf.h"
#include "safetensors.h"
#include "qwen4.h"
#include "../vocab.h"
#include "../kernels/ggml.h"
#include "../kernels/ggdot.h"
#include "../kernels/q4-mlx.h"
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

extern float cf_dot(const float *,const float *,int);

typedef struct {
    GgufTensor t;
    const unsigned char *data;
} Weight;
static Weight weights[2048],*banks[40][3],*table;
static int count,checking;
static Q4Source source;

typedef struct {
    unsigned short part,parts;
    unsigned required;
} Metadata;

static int metadata(FILE *f,const char *key,unsigned type,void *arg) {
    Metadata *m=arg;
    if (!strcmp(key,"split.no") || !strcmp(key,"split.count")) {
        unsigned short *v=!strcmp(key,"split.no") ? &m->part : &m->parts;
        return type!=2 || fread(v,2,1,f)!=1 ? -1 : 1;
    }
    const char *names[]={"qwen4exp.embedding_length","qwen4exp.expert_count",
        "qwen4exp.expert_used_count","qwen4exp.hyper_connection.count",
        "qwen4exp.ple.eos_token_id","qwen4exp.full_attention_interval",
        "qwen4exp.attention.indexer.top_k","qwen4exp.block_count"};
    int expected[]={2048,256,8,4,248044,4,2048,40};
    for (int i=0;i<8;i++) if (!strcmp(key,names[i])) {
        unsigned v;
        if (type!=4 || fread(&v,4,1,f)!=1 ||
            (v!=expected[i] && !(i==7 && v==41))) return -1;
        m->required|=1u<<i;
        return 1;
    }
    const char *arrays[]={"qwen4exp.ple.layer_multipliers","qwen4exp.ple.head_offsets",
                          "qwen4exp.ple.head_vocab_sizes"};
    long *values[]={source.mult,source.offsets,source.sizes};
    for (int i=0;i<3;i++) if (!strcmp(key,arrays[i])) {
        unsigned kind;
        long n;
        if (type!=9 || fread(&kind,4,1,f)!=1 || (kind!=10 && kind!=11) ||
            fread(&n,8,1,f)!=1 || n!=(i ? 16 : 3) || fread(values[i],8,n,f)!=n) return -1;
        m->required|=256u<<i;
        return 1;
    }
    return 0;
}

static int shard(FILE *f,int part,int *parts) {
    GgufInfo info;
    Metadata m={0,1,0};
    if (gguf_header(f,&info,metadata,&m) || m.part!=part || !m.parts || m.parts>64 ||
        info.tensors<1 || info.tensors>2048-count) return 1;
    if (!part) {
        if (strcmp(info.arch,"qwen4exp") || m.required!=2047) return 1;
        *parts=m.parts;
    } else if (*parts!=m.parts || m.required) return 1;
    int first=count;
    for (long i=0;i<info.tensors;i++) {
        GgufTensor *t=&weights[count].t;
        if (gguf_tensor(f,info.alignment,t)) return 1;
        for (int j=0;j<count;j++) if (!strcmp(weights[j].t.name,t->name)) return 1;
        count++;
    }
    long base=ftell(f);
    if (base<0 || fseek(f,0,SEEK_END)) return 1;
    base+=(-base)&(info.alignment-1);
    long size=ftell(f);
    if (size<=base) return 1;
    const unsigned char *map=mmap(NULL,size,PROT_READ,MAP_PRIVATE,fileno(f),0);
    if (map==MAP_FAILED) return 1;
    for (int i=first;i<count;i++) {
        GgufTensor *t=&weights[i].t;
        long bytes=gguf_bytes(t);
        if (bytes<=0 || bytes>size-base || t->offset>size-base-bytes) {
            fprintf(stderr,"Invalid or unsupported GGUF tensor %s (type %u)\n",t->name,t->type);
            return 1;
        }
        weights[i].data=map+base+t->offset;
    }
    if (!part && q4_tokenizer(f,&info)) {
        fprintf(stderr,"Cannot load Qwen4 GGUF tokenizer or PCRE2 runtime\n");
        return 1;
    }
    return 0;
}

static Weight *weight(int layer,const char *name,int cols,long rows,int experts) {
    char key[160];
    if (layer>=0) {
        snprintf(key,sizeof(key),"blk.%d.%s",layer,name);
        name=key;
    }
    for (int i=0;i<count;i++) {
        GgufTensor *t=&weights[i].t;
        if (strcmp(t->name,name)) continue;
        if (t->rank==1+(rows!=0)+(experts!=0) && t->dim[0]==cols &&
            (!rows || t->dim[1]==rows) && (!experts || t->dim[2]==experts)) return weights+i;
        break;
    }
    fprintf(stderr,"Missing or misshaped Qwen4 tensor %s\n",name);
    return NULL;
}

static int unpack(const Weight *w,long row,float *out) {
    int cols=w->t.dim[0],type=w->t.type;
    const unsigned char *p=w->data+row*gg_row_bytes(type,cols);
    if (type!=GG_F32) return gg_unpack(p,type,out,cols);
    memcpy(out,p,cols*sizeof(float));
    return 0;
}

static int ngram_row(long id,float *out) {
    return id<0 || id>=table->t.dim[1] || unpack(table,id,out);
}

static int expert(int layer,int id,int part,const float *x,float *out) {
    Weight *w=banks[layer][part];
    int cols=w->t.dim[0],rows=w->t.dim[1],type=w->t.type;
    long stride=gg_row_bytes(type,cols);
    int fused=gg_dot_supported(type,cols);
    float tmp[2048];
    for (int i=0;i<rows;i++) {
        long row=id*rows+i;
        const unsigned char *data=w->data+row*stride;
        if (fused) out[i]=gg_dot(data,type,x,cols);
        else {
            if (unpack(w,row,tmp)) return 1;
            out[i]=cf_dot(tmp,x,cols);
        }
    }
    return 0;
}

typedef struct {
    const Weight *w;
    const float *x;
    float *out;
    int n,rows;
    const int *pages;
} Tile;

static void project_rows(void *arg,int lane,int lanes) {
    Tile *p=arg;
    const Weight *w=p->w;
    int cols=w->t.dim[0],type=w->t.type;
    long stride=gg_row_bytes(type,cols);
    int fused=p->n==1 && gg_dot_supported(type,cols);
    float tmp[8192];
    for (int i=p->rows*lane/lanes;i<p->rows*(lane+1)/lanes;i++) {
        int row=p->pages ? vocab_token(p->pages,i) : i;
        const unsigned char *data=w->data+row*stride;
        if (fused) {
            p->out[i]=gg_dot(data,type,p->x,cols);
        } else {
            // Dequantize once for all prompt tokens in this tile.
            unpack(w,row,tmp);
            for (int j=0;j<p->n;j++) p->out[j*p->rows+i]=cf_dot(tmp,p->x+j*cols,cols);
        }
    }
}

static const Q4Backend *backend;

static Q4Matrix matrix(const Weight *w) {
    return (Q4Matrix){w->data,w->t.type,w->t.dim[1],w->t.dim[0],w->t.rank==3 ? w->t.dim[2] : 1};
}

static int group(const void **matrices,int count,const float *x,int n,float **out) {
    Q4Matrix m[4];
    if (count>4 || n>Q_TILE) return 1;
    for (int i=0;i<count;i++) m[i]=matrix(matrices[i]);
    int rc=backend->project(m,count,x,n,out);
    if (rc>=0) return rc;
    // The plugin declined this group before launching any work.
    for (int i=0;i<count;i++) {
        Tile tile={matrices[i],x,out[i],n,m[i].rows,NULL};
        q_parallel(project_rows,&tile);
    }
    return 0;
}

static int moe_shared(int layer,const float *x,int n,const int *ids,const int *widths,
                      const float *weights,const void *shared_down,
                      const float *shared_input,const float *shared_logit,float *out) {
    if (!backend->moe_shared) return -1;
    Q4Matrix m[3],shared=matrix((const Weight *)shared_down);
    for (int i=0;i<3;i++) m[i]=matrix(banks[layer][i]);
    return backend->moe_shared(layer,m,&shared,x,n,ids,widths,weights,
                               shared_input,shared_logit,out);
}

static int linear_attn(void *state,const void *filter,const float *norm,
                       const double *slope,const float *dt,
                       const void *const *weights,const float *x,int n,float *out) {
    if (!backend->linear_attn) return -1;
    Q4Matrix m[5];
    for (int i=0;i<5;i++) {
        const Tensor *t=weights[i];
        if (strcmp(t->dtype,"GGML")) return -1;
        m[i]=matrix((const Weight *)t->data);
    }
    return backend->linear_attn(state,m,filter,norm,slope,dt,x,n,out);
}

static int mix_hc(const void *down,const void *up,const float *normalized,
                  int n,float *out,float *injection) {
    if (!backend->hc_mix) return -1;
    Q4Matrix hc[]={matrix((const Weight *)down),matrix((const Weight *)up)};
    hc[0].rows+=4;
    return backend->hc_mix(hc,normalized,n,out,injection);
}

static int group_tensors(const void *const *tensors,int count,const float *x,int n,float **out) {
    Q4Matrix m[4];
    if (count<1 || count>4 || n<1 || n>8) return -1;
    for (int i=0;i<count;i++) {
        const Tensor *t=tensors[i];
        if (!strcmp(t->dtype,"GGML")) m[i]=matrix((const Weight *)t->data);
        else if (!strcmp(t->dtype,"BF16"))
            m[i]=(Q4Matrix){(const unsigned char *)t->data,GG_BF16,(int)t->shape[0],(int)t->shape[1],1};
        else return -1;
    }
    int rc=backend->project(m,count,x,n,out);
    return rc>=0 ? rc : -1;
}

static int routed(int layer,const float *x,int n,const int *ids,const int *widths,
                  const float *weights,float *out) {
    Q4Matrix m[3];
    for (int i=0;i<3;i++) m[i]=matrix(banks[layer][i]);
    // Older MLX plugins only expose the original three callbacks.
    if (!source.mix && backend->moe_layer)
        return backend->moe_layer(layer,m,x,n,ids,widths,weights,out);
    return backend->moe(m,x,n,ids,widths,weights,out);
}

static Q4FeedForward feed_forward[40];

static int mix(const void *down,const void *up,int ffn,const float *normalized,
               int n,float *out,float *injection,const void **next,int count,float **projected) {
    Q4Matrix hc[]={matrix(down),matrix(up)};
    // The four injection rows immediately follow the down projection.
    hc[0].rows+=4;
    Q4Matrix m[4];
    if (count>4 || n>Q_TILE) return 1;
    for (int i=0;i<count;i++) m[i]=matrix(next[i]);
    return backend->mix(hc,ffn<0 ? NULL : feed_forward+ffn,normalized,n,out,injection,m,count,projected);
}

int q4_enable_hip(void *lib,int workers,int quiet) {
    Q4HipInit init=lib ? dlsym(lib,"cfllm_q4_hip_v3") : NULL;
    long dense=0,bytes[40]={0};
    // Embeddings are sparse CPU lookups, including the 11 GB PLE table.
    for (int i=0;i<count;i++) {
        Weight *w=weights+i;
        if (w!=table && w->t.rank==2 && strcmp(w->t.name,"token_embd.weight"))
            dense+=gguf_bytes(&w->t);
    }
    for (int l=0;l<40;l++) {
        int type=banks[l][0]->t.type;
        if (type!=GG_Q3_K && type!=GG_IQ4_XS) { bytes[l]=-1; continue; }
        for (int j=0;j<3;j++) {
            Weight *w=banks[l][j];
            if (w->t.type!=type) bytes[l]=-1;
            else if (bytes[l]>=0) bytes[l]+=gguf_bytes(&w->t);
        }
    }
    if (!init || !(backend=init(dense,bytes,workers,&source.moe_layers))) {
        fprintf(stderr,"Qwen4 GGUF requires the Radeon plugin (make hip-plugin) and a HIP device\n");
        return 1;
    }
    source.group=group;
    source.project_tensors=group_tensors;
    source.moe=routed;
    source.delta=backend->delta;
    source.delta_copy=backend->delta_copy;
    source.delta_free=backend->delta_free;
    source.hc_mix=backend->hc_mix ? mix_hc : NULL;
    source.linear_attn=backend->linear_attn ? linear_attn : NULL;
    source.moe_shared=backend->moe_shared ? moe_shared : NULL;
    if (!quiet) fprintf(stderr,"Qwen4 GGUF: HIP projections and %d/40 Q3_K/IQ4_XS expert layers on device 0\n",
                        source.moe_layers);
    return 0;
}

static int (*mlx_block)(const Q4MLXBlock *,int,const float *,float *,float *,float *,float **);

static int (*mlx_chain)(const Q4MLXBlock *,const Q4MLXDelta *,int,int,
                        const float *,float *,float *,float *,float **);

static int (*mlx_attention_chain)(void *,const Q4MLXBlock *,const Q4MLXDelta *,int,int,
                                  float *,float *,float *,float **);

static int finish(Q4Pending *p,int n,const void *down,const void *up,
                  float *mixed,const void **next,int count,float **projected) {
    Q4MLXBlock b={0};
    b.feed=feed_forward+p->layer;
    if (p->projection) {
        b.output=matrix(p->projection);
        b.ffn[0]=matrix(p->down);
        b.ffn[0].rows+=4;
        b.ffn[1]=matrix(p->up);
        b.ffn_norm=p->norm;
    }
    if (down) {
        b.attn[0]=matrix(down);
        if (!p->logits) b.attn[0].rows+=4;
        b.attn[1]=matrix(up);
        b.attn_norm=p->next_norm;
        b.count=count;
        for (int i=0;i<count;i++) b.next[i]=matrix(next[i]);
    }
    p->projection=NULL;
    if (p->defer) {
        p->blocks[p->depth++]=b;
        return 0;
    }
    if (p->next_cache) {
        int depth=p->depth;
        void *src=p->attention_cache,*dst=p->next_cache;
        p->attention_cache=p->next_cache=NULL;
        p->depth=0;
        p->blocks[depth]=b;
        return source.bridge(src,dst,p->blocks,p->delta,depth,n,p->context,
                             p->streams,p->injection,mixed,projected);
    }
    if (p->best) {
        p->blocks[p->depth]=b;
        Q4MLXGreedy head=p->verify ? source.verify : source.greedy;
        return head(p->attention_cache,p->blocks,p->delta,p->depth,n,
                             p->context,p->streams,p->injection,p->best);
    }
    if (p->attention_cache || p->depth) {
        int depth=p->depth;
        p->blocks[depth]=b;
        p->depth=0;
        if (p->attention_cache) {
            void *cache=p->attention_cache;
            p->attention_cache=NULL;
            return mlx_attention_chain(cache,p->blocks,p->delta,depth,n,p->streams,
                                       p->injection,mixed,projected);
        }
        return mlx_chain(p->blocks,p->delta,depth,n,p->context,p->streams,p->injection,mixed,projected);
    }
    return mlx_block(&b,n,p->context,p->streams,p->injection,mixed,projected);
}

int q4_enable_mlx(void) {
    void *lib=dlopen("build/q4-mlx.dylib",RTLD_NOW|RTLD_LOCAL);
    if (!lib) { fprintf(stderr,"Cannot load Qwen4 MLX (make mlx): %s\n",dlerror()); return 1; }
    const Q4MLX *(*init)(void)=dlsym(lib,"q4_mlx_init");
    if (!init || !(backend=init())) {
        fprintf(stderr,"Cannot initialize MLX Metal for Qwen4 GGUF\n");
        return 1;
    }
    for (int l=0;l<40;l++) {
        Q4FeedForward *f=feed_forward+l;
        // Already checked by layout(). Keep the original F32 gates for MLX.
        f->router=matrix(weight(l,"ffn_gate_inp.weight",2048,256,0));
        f->shared_gate=matrix(weight(l,"ffn_gate_inp_shexp.weight",2048,0,0));
        f->shared_gate.rows=1;
        f->shared[0]=matrix(weight(l,"ffn_gate_shexp.weight",2048,512,0));
        f->shared[1]=matrix(weight(l,"ffn_up_shexp.weight",2048,512,0));
        f->shared[2]=matrix(weight(l,"ffn_down_shexp.weight",512,2048,0));
        for (int i=0;i<3;i++) f->experts[i]=matrix(banks[l][i]);
    }
    const Q4MLXAttention *(*attention)(void)=dlsym(lib,"q4_mlx_attention");
    if (attention) source.attention=attention();
    mlx_attention_chain=dlsym(lib,"q4_mlx_attention_chain");
    if (!getenv("CFLLM_Q4_MLX_CPU_HEAD")) source.greedy=dlsym(lib,"q4_mlx_greedy");
    const char *lookup=getenv("CFLLM_Q4_MLX_LOOKUP");
    if (source.greedy && lookup && !strcmp(lookup,"1")) source.verify=dlsym(lib,"q4_mlx_verify");
    source.bridge=dlsym(lib,"q4_mlx_bridge");
    source.chain_cutoff=mlx_attention_chain ? 256 : 0;
    const char *cutoff=getenv("CFLLM_Q4_MLX_CHAIN_AT");
    if (mlx_attention_chain && cutoff) {
        char *end;
        long value=strtol(cutoff,&end,10);
        if (*end || value<1 || value>Q_MAX_CONTEXT) {
            fprintf(stderr,"CFLLM_Q4_MLX_CHAIN_AT expects 1..%d positions\n",Q_MAX_CONTEXT);
            return 1;
        }
        source.chain_cutoff=value;
    }
    mlx_block=dlsym(lib,"q4_mlx_block");
    if (mlx_block && !getenv("CFLLM_Q4_MLX_SPLIT")) source.finish=finish;
    mlx_chain=dlsym(lib,"q4_mlx_chain");
    if (source.finish && mlx_chain && !getenv("CFLLM_Q4_MLX_CPU_DELTA"))
        source.state=dlsym(lib,"q4_mlx_state");
    if (source.state) source.clone=dlsym(lib,"q4_mlx_clone");
    source.moe_layers=40;
    source.mix=mix;
    source.group=group;
    source.moe=routed;
    return 0;
}

static int project(const void *matrix,const float *x,float *out,int n,int rows,const int *pages) {
    if (backend && !pages) return group(&matrix,1,x,n,&out);
    Tile tile={matrix,x,out,n,rows,pages};
    if (rows<128) project_rows(&tile,0,1);
    else q_parallel(project_rows,&tile);
    return 0;
}

static int embedding(const void *matrix,int token,float *out) {
    return unpack(matrix,token,out);
}

// The decoder uses zero-centred Gemma gammas. Only small parameters
// and the joined indexer need conversion to the native BF16 layout.
static int expand(Weight *w,unsigned short *dst,int norm) {
    float row[8192];
    int cols=w->t.dim[0],rows=w->t.rank==1 ? 1 : w->t.dim[1];
    if (cols>8192) return 1;
    for (int r=0;r<rows;r++) {
        if (unpack(w,r,row)) return 1;
        for (int j=0;j<cols;j++) {
            union {float f; unsigned u;} v;
            v.f=row[j]-norm;
            *dst++=(v.u+32767+((v.u>>16)&1))>>16;
        }
    }
    return 0;
}

static int dense(int l,const char *src,const char *dst,int rows,int cols,int norm) {
    Weight *w=weight(l,src,cols ? cols : rows,cols ? rows : 0,0);
    if (!w || checking) return !w;
    if (cols>=256 && strcmp(src,"ffn_gate_inp.weight"))
        return q4_tensor(l,dst,w,rows,cols,1);
    unsigned short *data=malloc(2L*rows*(cols ? cols : 1));
    if (!data || expand(w,data,norm)) return 1;
    // GGUF flattens the shared expert's one-row gate.
    if (!strcmp(src,"ffn_gate_inp_shexp.weight")) return q4_tensor(l,dst,data,1,2048,0);
    return q4_tensor(l,dst,data,rows,cols,0);
}

static int split(int l,const char *src,const char *a,const char *b,int n,int m,int cols) {
    Weight *w=weight(l,src,cols,n+m,0);
    if (!w || checking) return !w;
    Weight *head=malloc(2*sizeof(Weight));
    if (!head) return 1;
    Weight *tail=head+1;
    *head=*w;
    *tail=*w;
    tail->data+=n*gg_row_bytes(w->t.type,cols);
    tail->t.dim[1]=m;
    head->t.dim[1]=n;
    return q4_tensor(l,a,head,n,cols,1) || q4_tensor(l,b,tail,m,cols,1);
}

static int attention(int l) {
    if (l%4!=3) return
        split(l,"attn_qkv_gate.weight","linear_attn.in_proj_qkv.weight","linear_attn.in_proj_z.weight",8192,4096,2048) ||
        split(l,"ssm_beta_alpha.weight","linear_attn.in_proj_b.weight","linear_attn.in_proj_a.weight",32,32,2048) ||
        dense(l,"ssm_conv1d.weight","linear_attn.conv1d.weight",8192,4,0) ||
        dense(l,"ssm_a","linear_attn.A_log",32,0,0) ||
        dense(l,"ssm_dt.bias","linear_attn.dt_bias",32,0,0) ||
        dense(l,"ssm_norm.weight","linear_attn.norm.weight",128,0,0) ||
        dense(l,"ssm_out.weight","linear_attn.out_proj.weight",2048,4096,0);
    Weight *q=weight(l,"indexer.q_proj.weight",2048,512,0);
    Weight *k=weight(l,"indexer.k_proj.weight",2048,128,0);
    if (!q || !k) return 1;
    if (!checking) {
        unsigned short *data=malloc(640*2048*2);
        if (!data || expand(q,data,0) || expand(k,data+512*2048,0) ||
            q4_tensor(l,"self_attn.indexer.index_qk_proj.weight",data,640,2048,0)) return 1;
    }
    return dense(l,"attn_q.weight","self_attn.q_proj.weight",8192,2048,0) ||
        dense(l,"attn_k.weight","self_attn.k_proj.weight",512,2048,0) ||
        dense(l,"attn_v.weight","self_attn.v_proj.weight",512,2048,0) ||
        dense(l,"attn_output.weight","self_attn.o_proj.weight",2048,4096,0) ||
        dense(l,"attn_q_norm.weight","self_attn.q_norm.weight",256,0,1) ||
        dense(l,"attn_k_norm.weight","self_attn.k_norm.weight",256,0,1) ||
        dense(l,"indexer.q_norm.weight","self_attn.indexer.q_layernorm.weight",128,0,1) ||
        dense(l,"indexer.k_norm.weight","self_attn.indexer.k_layernorm.weight",128,0,1);
}

static int layout(void) {
    table=weight(-1,"per_layer_token_embd.weight",128,160003584,0);
    if (!table) return 1;
    for (int i=0;i<16;i++)
        if (source.offsets[i]<0 || source.sizes[i]<=0 ||
            source.sizes[i]>table->t.dim[1]-source.offsets[i]) return 1;
    for (int l=0;l<40;l++) {
        banks[l][0]=weight(l,"ffn_gate_exps.weight",2048,512,256);
        banks[l][1]=weight(l,"ffn_up_exps.weight",2048,512,256);
        banks[l][2]=weight(l,"ffn_down_exps.weight",512,2048,256);
        if (!banks[l][0] || !banks[l][1] || !banks[l][2] || attention(l) ||
            dense(l,"ffn_gate_inp.weight","mlp.gate.weight",256,2048,0) ||
            dense(l,"ffn_gate_inp_shexp.weight","mlp.shared_expert_gate.weight",2048,0,0) ||
            dense(l,"ffn_gate_shexp.weight","mlp.shared_expert.gate_proj.weight",512,2048,0) ||
            dense(l,"ffn_up_shexp.weight","mlp.shared_expert.up_proj.weight",512,2048,0) ||
            dense(l,"ffn_down_shexp.weight","mlp.shared_expert.down_proj.weight",2048,512,0) ||
            dense(l,"hc_attn_norm.weight","attn_hyper_connection.hc_norm.weight",8192,0,1) ||
            dense(l,"hc_ffn_norm.weight","mlp_hyper_connection.hc_norm.weight",8192,0,1) ||
            dense(l,"hc_attn_up.weight","attn_hyper_connection.input_mix_weight_up.weight",8192,256,0) ||
            dense(l,"hc_ffn_up.weight","mlp_hyper_connection.input_mix_weight_up.weight",8192,256,0) ||
            split(l,"hc_attn_down_inject.weight","attn_hyper_connection.input_mix_weight_down.weight",
                  "attn_hyper_connection.block_inject_weight.weight",256,4,8192) ||
            split(l,"hc_ffn_down_inject.weight","mlp_hyper_connection.input_mix_weight_down.weight",
                  "mlp_hyper_connection.block_inject_weight.weight",256,4,8192)) return 1;
    }
    return dense(1,"ple_key.weight","ple.key_proj.weight",8192,2048,0) ||
        dense(1,"ple_value.weight","ple.value_proj.weight",2048,2048,0) ||
        dense(1,"ple_norm_key.weight","ple.norm_key.weight",8192,0,1) ||
        dense(1,"ple_norm_query.weight","ple.norm_query.weight",8192,0,1) ||
        dense(1,"ple_norm_conv.weight","ple.norm_conv.weight",8192,0,1) ||
        dense(1,"ple_conv1d.weight","ple.conv1d.weight",8192,4,0) ||
        dense(-1,"output_hc_norm.weight","model.language_model.hyper_connection_mixer.hc_norm.weight",8192,0,1) ||
        dense(-1,"output_hc_down.weight","model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",256,8192,0) ||
        dense(-1,"output_hc_up.weight","model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",8192,256,0) ||
        dense(-1,"token_embd.weight","model.language_model.embed_tokens.weight",248320,2048,0) ||
        dense(-1,"output.weight","lm_head.weight",248320,2048,0);
}

int q4_gguf(const char *path,int inspect) {
    int parts=1;
    char file[4096],suffix[32];
    if (strlen(path)>=sizeof(file)) return 1;
    strcpy(file,path);
    for (int i=0;i<parts;i++) {
        if (i) {
            snprintf(suffix,sizeof(suffix),"-00001-of-%05d.gguf",parts);
            long start=(long)strlen(path)-(long)strlen(suffix);
            if (start<0 || strcmp(path+start,suffix)) {
                fprintf(stderr,"Open the first GGUF shard ending in %s\n",suffix);
                return 1;
            }
            snprintf(file+start,sizeof(file)-start,"-%05d-of-%05d.gguf",i+1,parts);
        }
        FILE *f=fopen(file,"rb");
        if (!f) { perror(file); return 1; }
        int bad=shard(f,i,&parts);
        fclose(f);
        if (bad) { fprintf(stderr,"Invalid Qwen4 GGUF shard %s\n",file); return 1; }
    }
    checking=1;
    if (layout()) return 1;
    if (inspect) {
        printf("Qwen4 GGUF shards=%d tensors=%d vocab=248320 layers=40\n",parts,count);
        return 0;
    }
    source.project=project;
    source.embedding=embedding;
    source.row=ngram_row;
    source.expert=expert;
    checking=0;
    return q4_bind(&source) || layout();
}
