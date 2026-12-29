// Bind checked GGUF views before allocating any decoder or device state.
#include "flash.h"
#include "../kernels/ggml.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static const FlashShape shapes[]={
    {"bitnet-b1.58","BitNet-b1.58-2B","",FLASH_BITNET,30,2560,6912,20,5,128,128,128256,128001,5e5f,1e-5f,332},
    {"llama","Falcon-E-1B","falcon_e",FLASH_FALCON,24,2048,9216,16,2,128,128,32768,11,1e6f,1e-5f,219},
    {"llama","Falcon-E-3B","falcon_e",FLASH_FALCON,32,2048,13312,16,2,128,128,32768,11,1e6f,1e-5f,291},
    {"glm4moelite","GLM-4.7-Flash","glm4",FLASH_GLM,47,2048,10240,20,20,256,64,154880,154820,1e6f,1e-5f,844},
    {"deepseek2","GLM-4.7-Flash","glm4",FLASH_GLM,47,2048,10240,20,1,256,64,154880,154820,1e6f,1e-5f,844},
    {"glm4","GLM-4.6V-Flash","glm4",FLASH_V,40,4096,13696,32,2,128,64,151552,151329,5e5f,1e-5f,523},
    {"llama","Reka-Flash-3","dbrx",FLASH_REKA,44,6144,19648,64,8,96,96,100352,100257,8e6f,1e-5f,399},
    {"qwen3vl","Sophon-32B","qwen2",FLASH_VL,64,5120,25600,64,8,128,128,151936,151645,5e6f,1e-6f,707},
    {"qwen3vlmoe","Salience-Flash","qwen2",FLASH_MOE,48,2048,6144,32,4,128,128,151936,151645,5e6f,1e-6f,579},
    {"qwen35","Qwen3.5-4B","qwen35",FLASH_HYBRID,32,2560,9216,16,4,256,64,248320,248046,1e7f,1e-6f,426},
    {"qwen35","Qwen3.5-9B","qwen35",FLASH_HYBRID,32,4096,12288,16,4,256,64,248320,248046,1e7f,1e-6f,427},
    {"qwen35","Micius-Flash","qwen35",FLASH_HYBRID,64,5120,17408,24,4,256,64,248320,248046,1e7f,1e-6f,755}
};

// Dense Qwen2 has Q/K/V biases and Qwen3 has Q/K norms. Each export
// may either tie the output to token_embd or store an output matrix.
static int dense_qwen(const GgufInfo *g) {
    int per=!strcmp(g->arch,"qwen3") ? 11 : !strcmp(g->arch,"qwen2") ? 12 : 0;
    if (!per || (g->vocab!=151936 && g->vocab!=152064 && !(per==11 && g->vocab==151669))) return 0;
    long n=g->tensors-2;
    return n>=per && n<=64*per+1 && n%per<=1 ? per : 0;
}

int flash_candidate(const GgufInfo *info) {
    if (!strcmp(info->arch,"gemma3") || !strcmp(info->arch,"qwen3moe")) return 1;
    if (!strcmp(info->arch,"llama") && info->vocab==128256) return 1;
    if (dense_qwen(info)) return 1;
    for (int i=0;i<sizeof(shapes)/sizeof(*shapes);i++)
        if (!strcmp(info->arch,shapes[i].arch) && info->vocab==shapes[i].vocab &&
            // Other exports reuse the same tokenizer. Keep generic
            // inspection for unrelated Llama and Qwen directories.
            (shapes[i].family==FLASH_GLM ? info->pairs==321649 :
             info->tensors==shapes[i].tensors)) return 1;
    return !strcmp(info->arch,"glm4moelite");
}

typedef struct {
    char key[128];
    double value;
} Field;
typedef struct {
    Field field[128];
    int count;
    char pre[64],model[64],projector[64];
    FlashVision *vision;
    int stats,scaled,chatml,think_tags;
    GgufTensor t[1536];
    int used[1536];
    long base,scores,types,nscores,ntypes;
} Directory;

static int meta(FILE *f,const char *key,unsigned type,void *arg) {
    Directory *d=arg;
    // Recognize control markers only. Never execute templates from a file.
    if (!strcmp(key,"tokenizer.chat_template") && type==8) {
        long n;
        if (fread(&n,8,1,f)!=1 || n<0 || n>1048576) return -1;
        char *format=malloc(n+1);
        if (!format || fread(format,1,n,f)!=n) { free(format); return -1; }
        format[n]=0;
        d->chatml=strstr(format,"<|im_start|>") && strstr(format,"<|im_end|>") &&
                  !strstr(format,"<|start_header_id|>");
        d->think_tags=strstr(format,"enable_thinking") || strstr(format,"<think>");
        free(format);
        return 1;
    }
    if (!strcmp(key,"tokenizer.ggml.scores") || !strcmp(key,"tokenizer.ggml.token_type")) {
        int scores=!strcmp(key,"tokenizer.ggml.scores");
        unsigned kind;
        long n;
        if (type!=9 || fread(&kind,4,1,f)!=1 || kind!=(scores ? 6 : 5) ||
            fread(&n,8,1,f)!=1 || n<0 || n>1048576) return -1;
        if (scores) { d->scores=ftell(f); d->nscores=n; }
        else { d->types=ftell(f); d->ntypes=n; }
        return fseek(f,4*n,SEEK_CUR) ? -1 : 1;
    }
    if (!strcmp(key,"gemma3.rope.scaling.type")) {
        char scaling[64];
        if (type!=8 || gguf_string(f,scaling,sizeof(scaling))) return -1;
        return strcmp(scaling,"none") && strcmp(scaling,"linear") ? -1 : 1;
    }
    if (!strcmp(key,"qwen3moe.rope.scaling.type") || !strcmp(key,"qwen3.rope.scaling.type") || !strcmp(key,"qwen2.rope.scaling.type")) {
        char scaling[64];
        if (type!=8 || gguf_string(f,scaling,sizeof(scaling))) return -1;
        if (strcmp(scaling,"none")) d->scaled=!strcmp(scaling,"yarn") ? 2 : 1;
        return 1;
    }
    if (d->vision && !strcmp(key,"clip.projector_type"))
        return type!=8 || *d->projector || gguf_string(f,d->projector,64) ? -1 : 1;
    if (d->vision && (!strcmp(key,"clip.vision.image_mean") || !strcmp(key,"clip.vision.image_std"))) {
        int which=!strcmp(key,"clip.vision.image_mean") ? 1 : 2;
        float *p=which==1 ? d->vision->mean : d->vision->std;
        unsigned kind;
        long count;
        if ((d->stats&which) || type!=9 || fread(&kind,4,1,f)!=1 || kind!=6 ||
            fread(&count,8,1,f)!=1 || count!=3 || fread(p,4,3,f)!=3) return -1;
        for (int i=0;i<3;i++) if (!(p[i]>0 && p[i]<1)) return -1;
        d->stats|=which;
        return 1;
    }
    if (!strcmp(key,"tokenizer.ggml.pre") || !strcmp(key,"tokenizer.ggml.model")) {
        char *p=!strcmp(key,"tokenizer.ggml.pre") ? d->pre : d->model;
        return type!=8 || *p || gguf_string(f,p,64) ? -1 : 1;
    }
    if ((type!=4 && type!=6 && type!=7) || !strncmp(key,"general.",8)) return 0;
    if (strlen(key)>=128 || d->count==128) return -1;
    for (int i=0;i<d->count;i++) if (!strcmp(d->field[i].key,key)) return -1;
    Field *b=&d->field[d->count++];
    strcpy(b->key,key);
    union { unsigned u; float f; } v;
    v.u=0;
    if (fread(&v,type==7 ? 1 : 4,1,f)!=1) return -1;
    b->value=type==6 ? (double)v.f : (double)v.u;
    return 1;
}

static double field(Directory *d,const char *arch,const char *name) {
    char key[256];
    snprintf(key,sizeof(key),"%s.%s",arch,name);
    for (int i=0;i<d->count;i++) if (!strcmp(d->field[i].key,key)) return d->field[i].value;
    return -1;
}

static int dimension(double value,int limit) {
    return value>=1 && value<=limit && value==(int)value ? (int)value : 0;
}

// Stay within FlashWork and the host/GPU attention kernels. All projection
// and normalization extents are checked again against the tensor directory.
static const FlashShape *qwen_shape(Flash *m,Directory *d,int per) {
    const char *a=m->info.arch;
    int layers=(m->info.tensors-2)/per;
    int width=dimension(field(d,a,"embedding_length"),6144);
    int ff=dimension(field(d,a,"feed_forward_length"),27648);
    int heads=dimension(field(d,a,"attention.head_count"),64);
    int kv=dimension(field(d,a,"attention.head_count_kv"),16);
    double key=field(d,a,"attention.key_length");
    int head=key<0 ? 128 : dimension(key,128);
    double eos=field(d,"tokenizer.ggml","eos_token_id");
    double base=field(d,a,"rope.freq_base"),eps=field(d,a,"attention.layer_norm_rms_epsilon");
    if (!width || width%32 || !ff || ff%32 || !heads || !kv || heads%kv ||
        (head!=64 && head!=128) || (per==12 && heads*head!=width) ||
        (eos!=151643 && eos!=151645) || !(base>=1 && base<=1e9) || !(eps>0 && eps<=0.01) ||
        field(d,a,"attention.sliding_window")>0) return NULL;
    const char *name=per==11 ? "Qwen3" : "Qwen2";
    if (d->scaled || m->info.vocab==151669) {
        // Bonsai uses the standard YaRN fast/slow cutoffs (32 and 1 turns).
        double factor=field(d,a,"rope.scaling.factor");
        double original=field(d,a,"rope.scaling.original_context_length");
        if (d->scaled!=2 || m->info.vocab!=151669 || factor!=4 || original!=16384 ||
            width!=4096 || layers!=36 || heads!=32 || kv!=8 || head!=128 ||
            base!=1e6 || ff!=12288 || m->info.tensors!=399) return NULL;
        name="Bonsai-8B";
        double low=floor(head*log(original/(32*6.283185307179586))/(2*log(base)));
        double high=ceil(head*log(original/6.283185307179586)/(2*log(base)));
        m->yarn_gain=1+0.1*log(factor);
        for (int j=0;j<head/2;j++) {
            double ramp=j<=low ? 0 : j>=high ? 1 : (j-low)/(high-low);
            m->yarn_freq[j]=pow(base,-2.0*j/head)*(1-ramp+ramp/factor);
        }
    }
    if (per==11 && width==2560 && layers==36 && ff==9728 && m->info.tensors==398) name="Sophon-4B";
    if (per==12 && width==5120 && layers==64 && ff==27648 && m->info.tensors==771) name="Sky-T1-Flash";
    m->dense=(FlashShape){a,name,"qwen2",per==11 ? FLASH_Q3 : FLASH_SKY,
        layers,width,ff,heads,kv,head,head,m->info.vocab,(int)eos,base,eps,m->info.tensors};
    return &m->dense;
}

static const FlashShape *moe_shape(Flash *m,Directory *d) {
    const char *a=m->info.arch;
    int layers=dimension(field(d,a,"block_count"),96);
    int width=dimension(field(d,a,"embedding_length"),4096);
    int ff=dimension(field(d,a,"feed_forward_length"),32768);
    int heads=dimension(field(d,a,"attention.head_count"),64);
    int kv=dimension(field(d,a,"attention.head_count_kv"),16);
    double key=field(d,a,"attention.key_length");
    int head=key<0 ? 128 : dimension(key,128);
    double expert=field(d,a,"expert_feed_forward_length");
    if (expert<0 && !(ff%8)) expert=ff/8;
    m->expert_ff=dimension(expert,4096);
    double eos=field(d,"tokenizer.ggml","eos_token_id");
    double base=field(d,a,"rope.freq_base"),eps=field(d,a,"attention.layer_norm_rms_epsilon");
    if (!layers || !width || width%32 || !ff || !heads || !kv || heads%kv ||
        (head!=64 && head!=128) || !m->expert_ff || m->expert_ff%32 ||
        (m->info.vocab!=151936 && m->info.vocab!=152064) ||
        (eos!=151643 && eos!=151645) || !(base>=1 && base<=1e9) || !(eps>0 && eps<=0.01) ||
        d->scaled || (m->info.tensors!=2+12*layers && m->info.tensors!=3+12*layers)) return NULL;
    m->dense=(FlashShape){a,"Qwen3 MoE","qwen2",FLASH_MOE,layers,width,ff,heads,kv,
        head,head,m->info.vocab,(int)eos,base,eps,m->info.tensors};
    return &m->dense;
}

static const FlashShape *llama3_shape(Flash *m,Directory *d) {
    const char *a=m->info.arch;
    int width=dimension(field(d,a,"embedding_length"),8192);
    int layers=dimension(field(d,a,"block_count"),80);
    int ff=dimension(field(d,a,"feed_forward_length"),32768);
    int heads=dimension(field(d,a,"attention.head_count"),64);
    int kv=dimension(field(d,a,"attention.head_count_kv"),16);
    double eos=field(d,"tokenizer.ggml","eos_token_id");
    double base=field(d,a,"rope.freq_base"),eps=field(d,a,"attention.layer_norm_rms_epsilon");
    if (m->info.vocab!=128256 || !width || !layers || !ff || ff%32 ||
        !heads || !kv || heads%kv || width%heads ||
        (width/heads!=64 && width/heads!=128) || field(d,"tokenizer.ggml","bos_token_id")!=128000 ||
        ((eos!=128001 && eos!=128009) && !(d->chatml && eos>=128000 && eos<128256 && eos==(int)eos)) ||
        !(base>=1 && base<=1e9) || !(eps>0 && eps<=0.01) ||
        field(d,a,"attention.sliding_window")>0 || field(d,a,"expert_count")>0) return NULL;
    m->dense=(FlashShape){a,"Llama 3","llama-bpe",FLASH_LLAMA3,layers,width,ff,heads,kv,
        width/heads,width/heads,128256,(int)eos,base,eps,m->info.tensors};
    return &m->dense;
}

static const FlashShape *gemma3_shape(Flash *m,Directory *d) {
    const char *a=m->info.arch;
    int width=dimension(field(d,a,"embedding_length"),8192);
    int layers=dimension(field(d,a,"block_count"),80);
    int ff=dimension(field(d,a,"feed_forward_length"),32768);
    int heads=dimension(field(d,a,"attention.head_count"),48);
    int kv=dimension(field(d,a,"attention.head_count_kv"),16);
    int head=dimension(field(d,a,"attention.key_length"),256);
    int eos=dimension(field(d,"tokenizer.ggml","eos_token_id"),FLASH_MAX_VOCAB-1);
    double base=field(d,a,"rope.freq_base"),eps=field(d,a,"attention.layer_norm_rms_epsilon");
    double local=field(d,a,"rope.freq_base_swa"),scale=field(d,a,"rope.scaling.factor");
    double period=field(d,a,"attention.sliding_window_pattern");
    m->window=dimension(field(d,a,"attention.sliding_window"),1048576);
    m->period=period<0 ? 6 : dimension(period,80);
    m->local_base=local<0 ? 10000 : local;
    m->rope_scale=scale<0 ? 1 : scale;
    if (!width || !ff || ff%32 || !heads || !kv || heads%kv || (head!=128 && head!=256) ||
        (layers!=18 && layers!=26 && layers!=34 && layers!=48 && layers!=62) ||
        !(base>=1 && base<=1e9) || !(eps>0 && eps<=0.01) || !m->period ||
        !(m->local_base>=1 && m->local_base<=1e9) || !(m->rope_scale>=1 && m->rope_scale<=1024) ||
        field(d,a,"final_logit_softcapping")>0 || field(d,"tokenizer.ggml","bos_token_id")!=2 ||
        !eos || eos>=m->info.vocab || m->info.vocab>FLASH_MAX_VOCAB || !m->info.tokens ||
        d->ntypes!=m->info.vocab || d->types<=0) return NULL;
    if (!strcmp(d->model,"llama")) {
        if (d->nscores!=m->info.vocab || d->scores<=0) return NULL;
        m->scores=d->scores;
    } else if (strcmp(d->model,"gpt2") || !m->info.merges ||
               m->info.pairs<1 || m->info.pairs>524288) return NULL;
    m->types=d->types;
    m->dense=(FlashShape){a,"Gemma 3","gemma3",FLASH_GEMMA3,layers,width,ff,heads,kv,
        head,head,m->info.vocab,eos,base,eps,m->info.tensors};
    return &m->dense;
}

static int identify(Flash *m,Directory *d,int diffusion) {
    const char *a=m->info.arch;
    if (diffusion) {
        // This export has no pre-tokenizer or context field. Accept only the
        // known block model, and never route it through causal Flash decode.
        if (strcmp(a,"qwen3-dllm") || strcmp(d->model,"qwen3") || m->info.vocab!=151936 ||
            m->info.tensors!=310 || m->info.pairs!=151387 || !m->info.merges || !m->info.tokens ||
            field(d,a,"attention.key_length")!=128 || field(d,a,"embedding_length")!=1024 ||
            field(d,"tokenizer.ggml","eos_token_id")!=151645) return 1;
        m->dense=(FlashShape){a,"Qwen3 BD3LM","qwen2",FLASH_Q3,28,1024,3072,16,8,128,128,
            151936,151645,1e6f,1e-6f,310};
    }
    int per=dense_qwen(&m->info);
    const FlashShape *s=per ? qwen_shape(m,d,per) : NULL;
    for (int i=0;i<sizeof(shapes)/sizeof(*shapes);i++)
        if (!strcmp(a,shapes[i].arch) && field(d,a,"embedding_length")==shapes[i].width &&
            (shapes[i].family==FLASH_GLM || m->info.tensors==shapes[i].tensors)) s=shapes+i;
    if (!strcmp(a,"llama") && m->info.vocab==128256) s=llama3_shape(m,d);
    if (!strcmp(a,"gemma3")) s=gemma3_shape(m,d);
    if (!strcmp(a,"qwen3moe")) s=moe_shape(m,d);
    if (diffusion) s=&m->dense;
    if (!s || (!diffusion && s->family!=FLASH_GEMMA3 && (strcmp(d->model,"gpt2") || strcmp(d->pre,s->pre) || m->info.vocab!=s->vocab ||
        !m->info.tokens || !m->info.merges || m->info.pairs<1 || m->info.pairs>480000 ||
        field(d,"tokenizer.ggml","eos_token_id")!=s->eos))) return 1;
    m->shape=s;
    m->chatml=s->family==FLASH_FALCON || (s->family==FLASH_LLAMA3 && d->chatml);
    if ((s->family==FLASH_BITNET || s->family==FLASH_FALCON) &&
        (field(d,"tokenizer.ggml","bos_token_id")!=(s->family==FLASH_BITNET ? 128000 : 1) ||
         field(d,a,"attention.sliding_window")>0)) return 1;
    m->chat_bos=!m->chatml || field(d,"tokenizer.ggml","add_bos_token")==1;
    m->think_tags=s->family==FLASH_HYBRID ||
        ((s->family==FLASH_Q3 || !strcmp(a,"qwen3moe")) && (!d->chatml || d->think_tags));
    m->chat=s->family==FLASH_BITNET ? "bitnet" :
            s->family==FLASH_GEMMA3 ? "gemma-turn" :
            s->family==FLASH_LLAMA3 && !m->chatml ? "llama-header" :
            s->family==FLASH_REKA ? "reka" : s->family<=FLASH_V ? "glm" :
            m->think_tags ? "chatml-thinking" : "chatml";
#define EXPECT(key,value) if (field(d,a,key)!=(value)) { fprintf(stderr,"Incompatible %s.%s\n",a,key); return 1; }
    EXPECT("block_count",s->layers)
    EXPECT("feed_forward_length",s->ff)
    EXPECT("attention.head_count",s->heads)
    EXPECT("attention.head_count_kv",s->kv)
    EXPECT("attention.layer_norm_rms_epsilon",s->eps)
    EXPECT("rope.freq_base",s->base)
    if (s->rot!=s->head || field(d,a,"rope.dimension_count")>=0) {
        EXPECT("rope.dimension_count",s->rot)
    }
    double ctx=field(d,a,"context_length");
    if (diffusion && ctx<0) ctx=40960;
    if (!(ctx>=1 && ctx<=1048576)) return 1;
    m->context=ctx;
    if (s->family==FLASH_GLM) {
        EXPECT("attention.q_lora_rank",768)
        EXPECT("attention.kv_lora_rank",512)
        EXPECT("attention.key_length",s->kv==1 ? 576 : 256)
        EXPECT("attention.value_length",s->kv==1 ? 512 : 256)
        EXPECT("attention.key_length_mla",s->kv==1 ? 256 : 576)
        EXPECT("attention.value_length_mla",s->kv==1 ? 256 : 512)
        EXPECT("leading_dense_block_count",1)
        EXPECT("expert_gating_func",2)
        EXPECT("expert_weights_scale",1.8f)
        EXPECT("expert_weights_norm",1)
        EXPECT("expert_shared_count",1)
        if (m->info.pairs!=321649) return 1;
    } else if (field(d,a,"attention.key_length")>=0 || field(d,a,"attention.value_length")>=0) {
        EXPECT("attention.key_length",s->head)
        if (!diffusion || field(d,a,"attention.value_length")>=0) { EXPECT("attention.value_length",s->head) }
    }
    if (!strcmp(a,"qwen3moe") && (field(d,a,"expert_shared_count")>0 ||
        field(d,a,"leading_dense_block_count")>0 || field(d,a,"attention.sliding_window")>0)) return 1;
    if (s->family==FLASH_GLM || s->family==FLASH_MOE) {
        EXPECT("expert_count",s->family==FLASH_GLM ? 64 : 128)
        EXPECT("expert_used_count",s->family==FLASH_GLM ? 4 : 8)
        if (!m->expert_ff) {
            EXPECT("expert_feed_forward_length",s->family==FLASH_GLM ? 1536 : 768)
        }
    }
    if (s->family==FLASH_HYBRID) {
        EXPECT("ssm.conv_kernel",4)
        EXPECT("ssm.state_size",128)
        EXPECT("ssm.group_count",16)
        EXPECT("ssm.time_step_rank",2*s->heads)
        EXPECT("ssm.inner_size",256*s->heads)
        EXPECT("full_attention_interval",4)
    }
#undef EXPECT
    return 0;
}

static int bind_view(Flash *m,Directory *d,FlashMatrix *w,int layer,const char *name,int x,int y,int z) {
    char key[256];
    if (layer<0) strcpy(key,name);
    else snprintf(key,sizeof(key),"blk.%d.%s",layer,name);
    for (int i=0;i<m->info.tensors;i++) {
        GgufTensor *t=d->t+i;
        if (strcmp(t->name,key)) continue;
        if (d->used[i] || t->rank!=(z ? 3 : y ? 2 : 1) || t->dim[0]!=x ||
            (y && t->dim[1]!=y) || (z && t->dim[2]!=z) || ((!y || x==4) && t->type!=GG_F32)) break;
        w->data=(const unsigned char *)m->map+d->base+t->offset;
        w->type=t->type;
        w->cols=x;
        w->rows=y ? y : 1;
        w->slices=z ? z : 1;
        if (m->shape->family==FLASH_BITNET || m->shape->family==FLASH_FALCON) {
            if (y && t->type!=(layer<0 ? GG_F16 : FLASH_I2_S)) break;
        }
        w->stride=t->type==FLASH_I2_S ? x/4 : gg_row_bytes(t->type,x);
        if (t->type==FLASH_I2_S) {
            float scale;
            memcpy(&scale,w->data+(long)w->rows*w->stride,4);
            if (!(scale>0 && scale<=0x1.fffffep127f)) break;
        }
        d->used[i]=1;
        return 0;
    }
    fprintf(stderr,"Missing or incompatible tensor %s\n",key);
    return 1;
}

static int bind_model(Flash *m,Directory *d) {
    const FlashShape *s=m->shape;
    int f=s->family,x=s->width,h=s->heads*s->head,k=s->kv*s->head;
    if (bind_view(m,d,&m->embed,-1,"token_embd.weight",x,s->vocab,0) ||
        bind_view(m,d,&m->final,-1,"output_norm.weight",x,0,0)) return 1;
    int tied=(f==FLASH_Q3 || f==FLASH_SKY) && m->info.tensors==2+s->layers*(f==FLASH_Q3 ? 11 : 12);
    if (f==FLASH_HYBRID && s->tensors==426) tied=1;
    if (m->expert_ff) tied=m->info.tensors==2+s->layers*12;
    if (f==FLASH_LLAMA3 || f==FLASH_GEMMA3) {
        tied=1;
        for (int i=0;i<m->info.tensors;i++) {
            const char *name=d->t[i].name;
            if (!strcmp(name,"output.weight")) tied=0;
            if (!strcmp(name,"rope_freqs.weight")) {
                if (bind_view(m,d,&m->freqs,-1,name,s->rot/2,0,0)) return 1;
                for (int j=0;j<s->rot/2;j++) {
                    float v=((const float *)m->freqs.data)[j];
                    if (!(v>0 && v<1e6f)) return 1;
                }
            }
        }
    }
    if (tied || f==FLASH_BITNET) m->out=m->embed;
    else if (bind_view(m,d,&m->out,-1,"output.weight",x,s->vocab,0)) return 1;
    for (int l=0;l<s->layers;l++) {
        FlashLayer *b=m->layer+l;
#define B(dst,name,u,v,z) if (bind_view(m,d,&b->dst,l,name,u,v,z)) return 1
#define W(dst,name,u,v) B(dst,name ".weight",u,v,0)
        W(norm,"attn_norm",x,0);
        if (f==FLASH_HYBRID) { W(ffn,"post_attention_norm",x,0); }
        else { W(ffn,"ffn_norm",x,0); }
        if (f==FLASH_GLM) {
            W(qa,"attn_q_a",x,768); W(qn,"attn_q_a_norm",768,0);
            W(q,"attn_q_b",768,h); W(ka,"attn_kv_a_mqa",x,576);
            W(kn,"attn_kv_a_norm",512,0);
            B(k,"attn_k_b.weight",192,512,20);
            B(v,"attn_v_b.weight",512,256,20);
            W(o,"attn_output",h,x);
        } else if (f==FLASH_HYBRID && l%4!=3) {
            int v=2*s->heads,c=4096+h;
            if (v==48) {
                W(q,"attn_qkv_gate",x,c+h); W(beta,"ssm_beta_alpha",x,2*v);
            } else {
                W(q,"attn_qkv",x,c); W(z,"attn_gate",x,h);
                W(beta,"ssm_beta",x,v); W(alpha,"ssm_alpha",x,v);
            }
            W(conv,"ssm_conv1d",4,c); B(dt,"ssm_dt.bias",v,0,0);
            B(decay,"ssm_a",v,0,0); W(qn,"ssm_norm",128,0); W(o,"ssm_out",h,x);
        } else {
            W(q,"attn_q",x,f==FLASH_HYBRID ? h*2 : h);
            W(k,"attn_k",x,k); W(v,"attn_v",x,k); W(o,"attn_output",h,x);
            if (f==FLASH_SKY || f==FLASH_V) {
                B(qb,"attn_q.bias",h,0,0); B(kb,"attn_k.bias",k,0,0); B(vb,"attn_v.bias",k,0,0);
            } else if (f==FLASH_BITNET) {
                W(attn_sub,"attn_sub_norm",h,0); W(ffn_sub,"ffn_sub_norm",s->ff,0);
            } else if (f!=FLASH_REKA && f!=FLASH_LLAMA3 && f!=FLASH_FALCON) {
                W(qn,"attn_q_norm",s->head,0); W(kn,"attn_k_norm",s->head,0);
            }
        }
        if ((f==FLASH_GLM && l) || f==FLASH_MOE) {
            int e=f==FLASH_GLM ? 64 : 128,r=f==FLASH_GLM ? 1536 : m->expert_ff ? m->expert_ff : 768;
            W(router,"ffn_gate_inp",x,e);
            B(eg,"ffn_gate_exps.weight",x,r,e); B(eu,"ffn_up_exps.weight",x,r,e);
            B(ed,"ffn_down_exps.weight",r,x,e);
            if (f==FLASH_GLM) {
                B(bias,"exp_probs_b.bias",e,0,0);
                W(gate,"ffn_gate_shexp",x,r); W(up,"ffn_up_shexp",x,r); W(down,"ffn_down_shexp",r,x);
            }
        } else {
            if (f==FLASH_V) {
                W(post,"post_attention_norm",x,0); W(postff,"post_ffw_norm",x,0);
                W(up,"ffn_up",x,2*s->ff);
            } else {
                if (f==FLASH_GEMMA3) {
                    W(post,"post_attention_norm",x,0); W(postff,"post_ffw_norm",x,0);
                }
                W(gate,"ffn_gate",x,s->ff); W(up,"ffn_up",x,s->ff);
            }
            W(down,"ffn_down",s->ff,x);
        }
#undef W
#undef B
    }
    for (int i=0;i<m->info.tensors;i++) if (!d->used[i]) {
        fprintf(stderr,"Unexpected tensor %s\n",d->t[i].name);
        return 1;
    }
    return 0;
}

void flash_close(Flash *m) {
    if (m->map) munmap(m->map,m->size);
    memset(m,0,sizeof(*m));
}

static int vision_view(Directory *d,const void **out,const char *name,int layer,
                       int type,int x,int y,int z,int w) {
    char key[128];
    if (layer<0) strcpy(key,name);
    else snprintf(key,sizeof(key),"v.blk.%d.%s.weight",layer,name);
    for (int i=0;i<182;i++) {
        const GgufTensor *t=d->t+i;
        if (strcmp(t->name,key)) continue;
        if (d->used[i] || t->rank!=(w ? 4 : y ? 2 : 1) || t->type!=type ||
            t->dim[0]!=x || (y && t->dim[1]!=y) || (w && (t->dim[2]!=z || t->dim[3]!=w))) break;
        *out=(const char *)d->vision->file.map+d->base+t->offset;
        d->used[i]=1;
        return 0;
    }
    fprintf(stderr,"Missing or incompatible projector tensor %s\n",key);
    return 1;
}

static int bind_vision(FlashVision *v,Directory *d) {
    if (v->file.info.tensors!=182 || strcmp(v->file.info.arch,"clip") ||
        strcmp(d->projector,"glm4v") || d->stats!=3 ||
        field(d,"clip","has_vision_encoder")!=1 || field(d,"clip","use_silu")!=1 ||
        field(d,"clip.vision","image_size")!=FV_SIDE || field(d,"clip.vision","patch_size")!=14 ||
        field(d,"clip.vision","block_count")!=24 || field(d,"clip.vision","attention.head_count")!=12 ||
        field(d,"clip.vision","projection_dim")!=4096 || field(d,"clip.vision","embedding_length")!=1536 ||
        field(d,"clip.vision","attention.layer_norm_epsilon")!=1e-5f) return 1;
#define V(dst,key,type,x,y,z,w) if (vision_view(d,&v->dst,key,-1,type,x,y,z,w)) return 1
    V(patch,"v.patch_embd.weight",GG_F16,14,14,3,1536);
    V(temporal,"v.patch_embd.weight.1",GG_F16,14,14,3,1536);
    V(bias,"v.patch_embd.bias",GG_F32,1536,0,0,0);
    V(norm,"v.norm_embd.weight",GG_F32,1536,0,0,0);
    V(positions,"v.position_embd.weight",GG_F32,1536,576,0,0);
    V(post,"v.post_ln.weight",GG_F32,1536,0,0,0);
    V(merge,"mm.patch_merger.weight",GG_F16,2,2,1536,4096);
    V(offset,"mm.patch_merger.bias",GG_F32,4096,0,0,0);
    V(fc,"mm.model.fc.weight",GG_F16,4096,4096,0,0);
    V(scale,"mm.post_norm.weight",GG_F32,4096,0,0,0);
    V(shift,"mm.post_norm.bias",GG_F32,4096,0,0,0);
    V(up,"mm.up.weight",GG_F16,4096,13696,0,0);
    V(gate,"mm.gate.weight",GG_F16,4096,13696,0,0);
    V(down,"mm.down.weight",GG_F16,13696,4096,0,0);
#undef V
    for (int i=0;i<24;i++) {
        VisionLayer *b=v->layer+i;
#define L(dst,key,x,y) if (vision_view(d,&b->dst,key,i,y ? GG_F16 : GG_F32,x,y,0,0)) return 1
        L(norm,"ln1",1536,0); L(ffn,"ln2",1536,0);
        L(qkv,"attn_qkv",1536,4608); L(out,"attn_out",1536,1536);
        L(gate,"ffn_gate",1536,4096); L(up,"ffn_up",1536,4096); L(down,"ffn_down",4096,1536);
#undef L
    }
    return 0;
}

// I2_S rows contain four 32-column groups per 32 bytes. A single
// little-endian FP32 scale and padding follow the complete matrix.
static long tensor_bytes(const Flash *m,const GgufTensor *t) {
    if (t->type!=FLASH_I2_S) return gguf_bytes(t);
    if (!m->shape || (m->shape->family!=FLASH_BITNET && m->shape->family!=FLASH_FALCON) ||
        t->rank!=2 || t->dim[0]%128 || t->dim[0]>13312 || t->dim[1]>13312) return 0;
    return t->dim[0]/4*t->dim[1]+32;
}

static int open_file(Flash *m,const char *path,FlashVision *vision,int diffusion) {
    memset(m,0,sizeof(*m));
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    Directory *d=calloc(1,sizeof(Directory));
    if (d) d->vision=vision;
    GgufInfo *g=&m->info;
    int bad=1;
    if (!d || gguf_header(f,g,meta,d) || g->alignment<4 ||
        g->tensors<1 || g->tensors>1536 || (!vision && identify(m,d,diffusion))) goto done;
    for (int i=0;i<g->tensors;i++) {
        GgufTensor *t=d->t+i;
        if (gguf_tensor(f,g->alignment,t)) goto done;
        if (diffusion && t->type!=(t->rank==1 ? GG_F32 : GG_Q4_0)) goto done;
        long bytes=tensor_bytes(m,t);
        if (bytes<=0) {
            fprintf(stderr,"Unsupported or invalid type %u in %s\n",t->type,t->name);
            goto done;
        }
        m->hist[t->type]++;
        for (int j=0;j<i;j++) {
            GgufTensor *p=d->t+j;
            long delta=t->offset-p->offset;
            if (!strcmp(p->name,t->name) || (delta>=0 ? delta<tensor_bytes(m,p) : -delta<bytes)) {
                fprintf(stderr,"Duplicate or overlapping tensor %s\n",t->name);
                goto done;
            }
        }
    }
    long pos=ftell(f);
    if (pos<0 || pos>268435456 || fseek(f,0,SEEK_END)) goto done;
    d->base=pos+((-pos)&(g->alignment-1));
    m->size=ftell(f);
    if (m->size<d->base) goto done;
    for (int i=0;i<g->tensors;i++)
        if (d->t[i].offset>m->size-d->base-tensor_bytes(m,d->t+i)) goto done;
    void *map=mmap(NULL,m->size,PROT_READ,MAP_PRIVATE,fileno(f),0);
    if (map==MAP_FAILED) goto done;
    m->map=map;
    bad=vision ? bind_vision(vision,d) : bind_model(m,d);
done:
    fclose(f);
    free(d);
    if (bad) {
        fprintf(stderr,"Invalid or unsupported Flash GGUF layout in %s\n",path);
        flash_close(m);
    }
    return bad;
}

int flash_diffusion_open(Flash *m,const char *path) { return open_file(m,path,NULL,1); }

int flash_open(Flash *m,const char *path) { return open_file(m,path,NULL,0); }

int flash_vision_open(FlashVision *v,const char *path) {
    memset(v,0,sizeof(*v));
    return open_file(&v->file,path,v,0);
}

long flash_cache(const FlashShape *s,int context) {
    if (s->family==FLASH_GLM) return 2L*s->layers*576*context;
    long kv=4L*s->kv*s->head*context;
    if (s->family!=FLASH_HYBRID) return s->layers*kv;
    long state=4L*(2*s->heads*128*128+3*(4096+s->heads*256));
    return s->layers/4*(kv+3*state);
}

int flash_inspect(const char *path,int context) {
    Flash m;
    if (flash_open(&m,path)) return 1;
    const char *names[42]={[0]="F32",[1]="F16",[2]="Q4_0",[3]="Q4_1",[6]="Q5_0",[7]="Q5_1",[8]="Q8_0",[12]="Q4_K",[13]="Q5_K",[14]="Q6_K",[20]="IQ4_NL",[23]="IQ4_XS",[30]="BF16",[GG_Q1_0]="Q1_0",[FLASH_I2_S]="I2_S"};
    if (!context) context=m.context<8192 ? m.context : 8192;
    long cache=flash_cache(m.shape,context);
    printf("family=%s layers=%d context=%d weights=%ld cache[%d]=%ld estimated_bytes=%ld\n",
           m.shape->name,m.shape->layers,m.context,m.size,context,cache,m.size+cache+4000000000L);
    printf("tokenizer=%s chat=%s\n",m.scores ? "sentencepiece-bpe" : m.shape->family==FLASH_BITNET ? "llama-bpe" : m.shape->pre,m.chat);
    for (int i=0;i<42;i++) if (m.hist[i]) printf("%s=%d ",names[i],m.hist[i]);
    putchar('\n');
    flash_close(&m);
    return 0;
}
