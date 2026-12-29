// Checked views into one read-only GGUF. Both standalone text weights and
// Ollama's combined text/vision file have the same dense text layout.
#include "gemma4.h"
#include "../kernels/ggml.h"
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int global(int layer) { return layer%6==5; }

typedef struct { const char *name; int type; float value; } Property;
static const Property expected[]={
    {"context_length",4,G4_CONTEXT}, {"block_count",4,G4_LAYERS}, {"embedding_length",4,G4_D},
    {"feed_forward_length",4,G4_FF}, {"attention.head_count",4,G4_HEADS},
    {"attention.key_length",4,512}, {"attention.value_length",4,512},
    {"attention.key_length_swa",4,256}, {"attention.value_length_swa",4,256},
    {"attention.sliding_window",4,G4_WINDOW}, {"attention.shared_kv_layers",4,0},
    {"embedding_length_per_layer_input",4,0}, {"rope.dimension_count",4,512},
    {"rope.dimension_count_swa",4,256}, {"rope.freq_base",6,1000000},
    {"rope.freq_base_swa",6,10000}, {"attention.layer_norm_rms_epsilon",6,1e-6f},
    {"final_logit_softcapping",6,30}
};
enum { PROPS=sizeof(expected)/sizeof(*expected) };

typedef struct { unsigned seen,ff; } Shape;

static int check(FILE *f,const char *key,unsigned type,void *arg) {
    if (strncmp(key,"gemma4.",7)) return 0;
    key+=7;
    Shape *shape=arg;
    unsigned *seen=&shape->seen;
    for (int i=0;i<PROPS;i++) {
        const Property *p=expected+i;
        if (strcmp(key,p->name)) continue;
        union { unsigned u; float x; } v;
        if ((*seen & (1u<<i)) || type!=p->type || fread(&v,4,1,f)!=1) return -1;
        if (!strcmp(key,"feed_forward_length")) {
            if (!v.u || v.u>G4_FF || v.u%256) return -1;
            shape->ff=v.u;
        } else if (type==4 ? v.u!=(unsigned)p->value : v.x!=p->value) return -1;
        *seen |= 1u<<i;
        return 1;
    }
    int pattern=!strcmp(key,"attention.sliding_window_pattern");
    if (!pattern && strcmp(key,"attention.head_count_kv")) return 0;
    unsigned bit=1u<<(PROPS+pattern),kind;
    long count;
    if ((*seen&bit) || type!=9 || fread(&kind,4,1,f)!=1 || (pattern ? kind!=7 : (kind!=4 && kind!=5)) ||
        fread(&count,8,1,f)!=1 || count!=G4_LAYERS) return -1;
    for (int i=0;i<G4_LAYERS;i++) {
        unsigned v=0;
        if (fread(&v,pattern ? 1 : 4,1,f)!=1 ||
            v!=(pattern ? !global(i) : global(i) ? 4 : 16)) return -1;
    }
    *seen |= bit;
    return 1;
}

typedef struct {
    GgufTensor t;
    long bytes;
    int used;
} Entry;

typedef struct {
    const unsigned char *base;
    int count;
    Entry *entries;
} Directory;

// Size the full directory, including skipped vision weights, before exposing
// any pointers. All products and interval ends are bounded by the file.
static int directory(FILE *f,G4Model *m,Directory *d,unsigned align) {
    if (align<4 || align>65536) return 1;
    for (int i=0;i<d->count;i++) {
        GgufTensor *t=&d->entries[i].t;
        if (gguf_tensor(f,align,t)) return 1;
    }
    long pos=ftell(f);
    if (pos<0 || fseek(f,0,SEEK_END)) return 1;
    m->size=ftell(f);
    long pad=(-pos)&(align-1);
    if (m->size<=pos || m->size-pos<=pad) return 1;
    long size=m->size-pos-pad;
    for (int i=0;i<d->count;i++) {
        Entry *e=d->entries+i;
        GgufTensor *t=&e->t;
        long bytes=gguf_bytes(t);
        if (bytes<=0) {
            fprintf(stderr,"Unsupported GGML type or row width for %s (type %u)\n",t->name,t->type);
            return 1;
        }
        if (t->offset>size-bytes) return 1;
        e->bytes=bytes;
        for (int j=0;j<i;j++) {
            Entry *prev=d->entries+j;
            if (!strcmp(prev->t.name,t->name) ||
                (prev->t.offset<t->offset+bytes && t->offset<prev->t.offset+prev->bytes)) return 1;
        }
    }
    // Metal wires the entire no-copy buffer on first use. Share the
    // read-only file pages so the driver need not make private copies.
#if defined(__APPLE__) || defined(__CF_TARGET_DARWIN__)
    int flags=MAP_SHARED;
#else
    int flags=MAP_PRIVATE;
#endif
    void *p=mmap(NULL,m->size,PROT_READ,flags,fileno(f),0);
    if (p==MAP_FAILED) return 1;
    m->mapping=p;
    d->base=(const unsigned char *)p+pos+pad;
    return 0;
}

static GgufTensor *take(Directory *d,int layer,const char *field) {
    char name[128];
    if (layer<0) snprintf(name,sizeof(name),"%s.weight",field);
    else snprintf(name,sizeof(name),"blk.%d.%s.weight",layer,field);
    for (int i=0;i<d->count;i++) {
        Entry *e=d->entries+i;
        if (!e->used && !strcmp(e->t.name,name)) {
            e->used=1;
            return &e->t;
        }
    }
    return NULL;
}

static const float *vector(Directory *d,int layer,const char *field,int width) {
    GgufTensor *t=take(d,layer,field);
    if (!t || t->type!=GG_F32 || t->rank!=1 || t->dim[0]!=width) return NULL;
    return (const float *)(d->base+t->offset);
}

static int matrix(Directory *d,int layer,const char *field,int cols,int rows,G4Matrix *w) {
    GgufTensor *t=take(d,layer,field);
    if (!t || !gg_row_bytes(t->type,cols) || t->rank!=2 ||
        t->dim[0]!=cols || t->dim[1]!=rows) return 1;
    w->data=d->base+t->offset;
    w->type=t->type;
    w->cols=cols;
    w->rows=rows;
    w->stride=gg_row_bytes(t->type,cols);
    return 0;
}

static int bind_weights(Directory *d,G4Model *m,int ff) {
    m->freq=vector(d,-1,"rope_freqs",256);
    m->norm=vector(d,-1,"output_norm",G4_D);
    if (!m->freq || !m->norm || matrix(d,-1,"token_embd",G4_D,G4_VOCAB,&m->embed)) return 1;
    for (int i=0;i<G4_LAYERS;i++) {
        G4Layer *b=m->layers+i;
        b->width=global(i) ? 512 : 256;
        b->kv=global(i) ? 2048 : 4096;
        int q=G4_HEADS*b->width;
        b->input=vector(d,i,"attn_norm",G4_D);
        b->qnorm=vector(d,i,"attn_q_norm",b->width);
        b->knorm=vector(d,i,"attn_k_norm",b->width);
        b->post=vector(d,i,"post_attention_norm",G4_D);
        b->ffn=vector(d,i,"ffn_norm",G4_D);
        b->out=vector(d,i,"post_ffw_norm",G4_D);
        b->scale=vector(d,i,"layer_output_scale",1);
        if (!b->input || !b->qnorm || !b->knorm || !b->post || !b->ffn || !b->out || !b->scale ||
            matrix(d,i,"attn_q",G4_D,q,&b->q) || matrix(d,i,"attn_k",G4_D,b->kv,&b->k) ||
            (!global(i) && matrix(d,i,"attn_v",G4_D,b->kv,&b->v)) ||
            matrix(d,i,"attn_output",q,G4_D,&b->o) ||
            matrix(d,i,"ffn_gate",G4_D,ff,&b->gate) ||
            matrix(d,i,"ffn_up",G4_D,ff,&b->up) ||
            matrix(d,i,"ffn_down",ff,G4_D,&b->down)) return 1;
    }
    for (int i=0;i<d->count;i++) {
        Entry *e=d->entries+i;
        if (!e->used && strncmp(e->t.name,"v.",2) && strncmp(e->t.name,"mm.",3)) return 1;
        if (e->used && e->t.rank==2 && e->t.type!=GG_Q4_K && e->t.type!=GG_Q6_K)
            m->staged=1;
    }
    return 0;
}

void g4_close(G4Model *m) {
    if (m->mapping) munmap(m->mapping,m->size);
    g4_tokenizer_free(m->tokenizer);
    memset(m,0,sizeof(*m));
}

int g4_open(G4Model *m,const char *path) {
    memset(m,0,sizeof(*m));
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    GgufInfo info;
    Directory d={0};
    Shape shape={0};
    int bad=gguf_header(f,&info,check,&shape) || strcmp(info.arch,"gemma4") ||
            shape.seen!=(1u<<(PROPS+2))-1 || info.tensors<833 || info.tensors>2048 ||
            info.vocab!=G4_VOCAB || info.pairs!=514906;
    if (!bad) {
        d.count=info.tensors;
        d.entries=calloc(d.count,sizeof(Entry));
        bad=!d.entries || directory(f,m,&d,info.alignment) || bind_weights(&d,m,shape.ff) ||
            !(m->tokenizer=g4_tokenizer(f,&info));
    }
    free(d.entries);
    fclose(f);
    if (bad) {
        fprintf(stderr,"Expected a complete dense Gemma 4 31B GGUF with supported GGML matrices\n");
        g4_close(m);
    }
    return bad;
}
