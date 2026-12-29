#include "gptoss.h"
#include "gguf.h"
#include "../kernels/ggml.h"
#include <limits.h>
#include "formats.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int gguf_string(FILE *f, char *s, long cap) {
    long n;
    if (fread(&n,8,1,f)!=1 || n<0 || n>=cap || fread(s,1,n,f)!=n || memchr(s,0,n)) return 1;
    s[n]=0;
    return 0;
}

static int skip(FILE *f, unsigned type, long count) {
    int sizes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type>=13 || count<0 || count>GGUF_MAX_ARRAY || type==9) return 1;
    if (type!=8) return fseek(f,count*sizes[type],SEEK_CUR);
    // Keep tokenizer strings in the stdio read buffer. Seeking for each
    // short token or merge can discard the rest of the buffered page.
    unsigned char scratch[256];
    for (long i=0; i<count; i++) {
        long n;
        if (fread(&n,8,1,f)!=1 || n<0 || n>GGUF_MAX_STRING) return 1;
        if (n>sizeof(scratch)) {
            // Read the last byte too, since a seek can pass EOF.
            if (fseek(f,n-1,SEEK_CUR)) return 1;
            n=1;
        }
        if (fread(scratch,1,n,f)!=n) return 1;
    }
    return 0;
}

static int header(FILE *f,GgufInfo *info,StoryPack *p,int gptoss,GptWeights *g,
                  GgufCheck check,void *arg) {
    unsigned magic;
    memset(info,0,sizeof(*info));
    info->alignment=32;
    if (fread(&magic,4,1,f)!=1 || magic!=0x46554747 || fread(&info->version,4,1,f)!=1 ||
        info->version<2 || info->version>3 || fread(&info->tensors,8,1,f)!=1 ||
        fread(&info->keys,8,1,f)!=1 || info->keys<0 || info->keys>100000 ||
        info->tensors<0 || info->tensors>1000000) return 1;
    char key[512];
    unsigned *alignment=&info->alignment;
    int tokens=0, scores=0;
    for (long i=0; i<info->keys; i++) {
        unsigned type;
        if (gguf_string(f,key,sizeof(key)) || fread(&type,4,1,f)!=1) return 1;
        if (check) {
            int rc=check(f,key,type,arg);
            if (rc<0) return 1;
            if (rc) continue;
        }
        if (!strcmp(key,"general.architecture")) {
            if (*info->arch || type!=8 || gguf_string(f,info->arch,sizeof(info->arch))) return 1;
        } else if (!strcmp(key,"general.alignment")) {
            if (type!=4 || fread(alignment,4,1,f)!=1 || !*alignment ||
                *alignment>65536 || (*alignment & (*alignment-1))) return 1;
        } else if (type==9) {
            long n;
            if (fread(&type,4,1,f)!=1 || fread(&n,8,1,f)!=1) return 1;
            if (type==8 && !strcmp(key,"tokenizer.ggml.tokens")) {
                if (info->tokens) return 1;
                info->tokens=ftell(f);
                info->vocab=n;
            }
            if (type==8 && !strcmp(key,"tokenizer.ggml.merges")) {
                if (info->merges) return 1;
                info->merges=ftell(f);
                info->pairs=n;
            }
            if (g && !strcmp(key,"tokenizer.ggml.tokens")) {
                if (type!=8 || n!=201088) return 1;
                g->tokens_offset=ftell(f);
            }
            if (p && !strcmp(key,"tokenizer.ggml.tokens")) {
                if (type!=8 || n!=512) return 1;
                for (int j=0; j<512; j++) {
                    char word[64];
                    if (gguf_string(f,word,sizeof(word))) return 1;
                    char *marker;
                    while ((marker=strstr(word,"▁"))) {
                        *marker=' ';
                        memmove(marker+1,marker+3,strlen(marker+3)+1);
                    }
                    if (!word[0] || strlen(word)>7) return 1;
                    strcpy(p->vocab[j],word);
                }
                tokens=1;
            } else if (p && !strcmp(key,"tokenizer.ggml.scores")) {
                if (type!=6 || n!=512 || fread(p->scores,4,512,f)!=512) return 1;
                scores=1;
            } else if (skip(f,type,n)) return 1;
        } else if (p && (!strcmp(key,"llama.attention.head_count") ||
                         !strcmp(key,"llama.attention.head_count_kv"))) {
            unsigned heads;
            if (type!=4 || fread(&heads,4,1,f)!=1 || heads!=(strstr(key,"_kv")?4:8)) return 1;
        } else if (skip(f,type,1)) return 1;
    }
    if (gptoss) return strcmp(info->arch,"gptoss") && strcmp(info->arch,"gpt-oss");
    return p && (!tokens || !scores || strcmp(info->arch,"llama"));
}

int gguf_header(FILE *f,GgufInfo *info,GgufCheck check,void *arg) {
    return header(f,info,NULL,0,NULL,check,arg);
}

int gguf_tensor(FILE *f,unsigned alignment,GgufTensor *t) {
    if (gguf_string(f,t->name,sizeof(t->name)) || !*t->name ||
        fread(&t->rank,4,1,f)!=1 || !t->rank || t->rank>4 ||
        fread(t->dim,8,t->rank,f)!=t->rank || fread(&t->type,4,1,f)!=1 ||
        fread(&t->offset,8,1,f)!=1 || t->offset<0 || t->offset%alignment) return 1;
    for (int i=0;i<t->rank;i++) if (t->dim[i]<1) return 1;
    return 0;
}

int gguf_magic(const char *path) {
    FILE *f=fopen(path,"rb");
    if (!f) return 0;
    unsigned magic;
    int yes=fread(&magic,4,1,f)==1 && magic==0x46554747;
    fclose(f);
    return yes;
}

// Exact byte count for known encodings. Zero means an unrecognized type,
// which can still be downloaded and inspected. Negative means malformed.
long gguf_bytes(const GgufTensor *t) {
    if (!gg_row_bytes(t->type,256)) return 0;
    if (t->dim[0]>INT_MAX) return -1;
    long bytes=gg_row_bytes(t->type,t->dim[0]);
    if (!bytes) return -1;
    for (int j=1;j<t->rank;j++) {
        if (t->dim[j]>LONG_MAX/bytes) return -1;
        bytes*=t->dim[j];
    }
    return bytes;
}

// A hashed URL has no human-readable file name. Read general.name when
// present, and keep the regular GGUF header reader's bounds checks.
static int model_name(FILE *file,const char *key,unsigned type,void *arg) {
    if (type!=8 || strcmp(key,"general.name")) return 0;
    long pos=ftell(file);
    if (!gguf_string(file,arg,256)) return 1;
    *(char *)arg=0;
    return pos<0 || fseek(file,pos,SEEK_SET) ? -1 : 0;
}

static int probe(const char *path,GgufInfo *info,int directory,char *name) {
    FILE *f=fopen(path,"rb");
    if (!f) { if (!name) perror(path); return 1; }
    int bad=gguf_header(f,info,name ? model_name : NULL,name);
    if (!bad && directory) {
        long last=0;
        for (long i=0;i<info->tensors;i++) {
            GgufTensor t;
            if (gguf_tensor(f,info->alignment,&t)) { bad=1; break; }
            long bytes=gguf_bytes(&t);
            if (!bytes) bytes=1;
            if (bytes<0 || t.offset>LONG_MAX-bytes) { bad=1; break; }
            if (t.offset+bytes>last) last=t.offset+bytes;
        }
        long pos=ftell(f);
        long pad=(-pos)&(info->alignment-1);
        if (!info->tensors || !*info->arch || pos<0 || fseek(f,0,SEEK_END) ||
            ftell(f)-pos-pad<last) bad=1;
    }
    fclose(f);
    if (bad && !name) fprintf(stderr,"Invalid or incomplete GGUF in %s\n",path);
    return bad;
}

int gguf_probe(const char *path,GgufInfo *info,int directory) {
    return probe(path,info,directory,NULL);
}

int gguf_describe(const char *path,GgufInfo *info,char name[256]) {
    *name=0;
    return probe(path,info,1,name);
}

// GGUF dimensions are listed fastest axis first. Type 30 is BF16, 39 is MXFP4.
typedef struct { const char *name; int type, x, y, z; } GptField;
static const GptField fields[]={
    {"ffn_gate_exps.weight",39,2880,2880,32}, {"ffn_up_exps.weight",39,2880,2880,32},
    {"ffn_down_exps.weight",39,2880,2880,32}, {"ffn_gate_exps.bias",0,2880,32,0},
    {"ffn_up_exps.bias",0,2880,32,0}, {"ffn_down_exps.bias",0,2880,32,0},
    {"ffn_gate_inp.weight",0,2880,32,0}, {"ffn_gate_inp.bias",0,32,0,0},
    {"ffn_norm.weight",0,2880,0,0},
    {"attn_q.weight",30,2880,4096,0}, {"attn_k.weight",30,2880,512,0},
    {"attn_v.weight",30,2880,512,0}, {"attn_out.weight",30,4096,2880,0},
    {"attn_q.bias",0,4096,0,0}, {"attn_k.bias",0,512,0,0},
    {"attn_v.bias",0,512,0,0}, {"attn_out.bias",0,2880,0,0},
    {"attn_norm.weight",0,2880,0,0}, {"attn_sinks",0,64,0,0},
    {"token_embd.weight",30,2880,201088,0}, {"output.weight",30,2880,201088,0},
    {"output_norm.weight",0,2880,0,0}
};

static int expert_directory(FILE *f, long tensors, unsigned align, GptWeights *g) {
    enum { PER_LAYER=19, GLOBAL=PER_LAYER*GPT_LAYERS, TOTAL=GLOBAL+3 };
    long offsets[TOTAL], sizes[TOTAL], expanded=0;
    unsigned char q8[TOTAL];
    if (tensors!=TOTAL || (g && g->tokens_offset<=0)) return 1;
    memset(sizes,0,sizeof(sizes));
    for (long i=0; i<tensors; i++) {
        char name[256];
        unsigned rank, type;
        long dims[4], offset;
        if (gguf_string(f,name,sizeof(name)) || fread(&rank,4,1,f)!=1 || !rank || rank>4 ||
            fread(dims,8,rank,f)!=rank || fread(&type,4,1,f)!=1 || fread(&offset,8,1,f)!=1 ||
            offset<0 || offset%align) return 1;
        const char *suffix=name;
        int layer=0, j=PER_LAYER, stop=PER_LAYER+3;
        if (!strncmp(name,"blk.",4)) {
            char prefix[32];
            for (;layer<GPT_LAYERS;layer++) {
                snprintf(prefix,sizeof(prefix),"blk.%d.",layer);
                if (!strncmp(name,prefix,strlen(prefix))) break;
            }
            if (layer==GPT_LAYERS) return 1;
            suffix+=strlen(prefix);
            // Ollama and llama.cpp use different names for these four tensors.
            if (!strcmp(suffix,"attn_output.weight")) suffix="attn_out.weight";
            else if (!strcmp(suffix,"attn_output.bias")) suffix="attn_out.bias";
            else if (!strcmp(suffix,"attn_sinks.weight")) suffix="attn_sinks";
            else if (!strcmp(suffix,"post_attention_norm.weight")) suffix="ffn_norm.weight";
            j=0;
            stop=PER_LAYER;
        }
        while (j<stop && strcmp(suffix,fields[j].name)) j++;
        if (j==stop) return 1;
        const GptField *d=fields+j;
        int idx=j<PER_LAYER ? layer*PER_LAYER+j : GLOBAL+j-PER_LAYER;
        q8[idx]=type==GG_Q8_0 && d->type==GG_BF16;
        if (sizes[idx] || (!q8[idx] && type!=d->type) || rank!=(d->z ? 3 : d->y ? 2 : 1) ||
            dims[0]!=d->x || (d->y && dims[1]!=d->y) || (d->z && dims[2]!=d->z)) return 1;
        offsets[idx]=offset;
        if (q8[idx]) {
            sizes[idx]=gg_row_bytes(type,d->x)*d->y;
            expanded+=2L*d->x*d->y;
        } else sizes[idx]=type==39 ? GPT_ROW*GPT_WIDTH*GPT_EXPERTS :
            (long)d->x*(d->y ? d->y : 1)*(type==30 ? 2 : 4);
    }
    long pos=ftell(f);
    if (pos<0 || fseek(f,0,SEEK_END)) return 1;
    long base=(pos+align-1)/align*align;
    long end=ftell(f);
    if (end<base) return 1;
    for (int i=0;i<TOTAL;i++) {
        if (offsets[i]>end-base-sizes[i]) return 1;
        for (int j=0;j<i;j++) {
            if (offsets[i]<offsets[j]+sizes[j] && offsets[j]<offsets[i]+sizes[i]) return 1;
        }
    }
    if (!g) {
        printf("GPT-OSS 20B layers=24 experts=32 MXFP4 tensors=72 expert_bytes=%ld expanded_bytes=%ld\n",72*sizes[0],expanded);
        return 0;
    }
    void *map=mmap(NULL,end,PROT_READ,MAP_PRIVATE,fileno(f),0);
    if (map==MAP_FAILED) return 1;
    g->mapping=map;
    g->size=end;
    // ggml-org stores dense matrices as Q8_0. Keep the experts mapped
    // and expand just these matrices once for the existing BF16 kernels.
    unsigned short *dst=NULL;
    if (expanded) {
        g->expanded=malloc(expanded);
        if (!g->expanded) {
            fprintf(stderr,"Cannot allocate %ld bytes for Q8_0 expansion\n",expanded);
            gpt_close(g);
            return 1;
        }
        dst=g->expanded;
    }
    const void *data[TOTAL];
    for (int i=0;i<TOTAL;i++) {
        const unsigned char *src=(const unsigned char *)map+base+offsets[i];
        data[i]=src;
        if (q8[i]) {
            gg_q8_bf16(src,sizes[i],dst);
            data[i]=dst;
            dst+=sizes[i]/34*32;
        }
    }
    for (int l=0;l<GPT_LAYERS;l++) {
        const void **p=data+l*PER_LAYER;
        GptMoe *m=&g->layers[l];
        m->gate=p[0]; m->up=p[1]; m->down=p[2];
        m->gate_bias=p[3]; m->up_bias=p[4]; m->down_bias=p[5];
        m->router=p[6]; m->router_bias=p[7]; m->norm=p[8];
        GptAttention *a=&g->attn[l];
        a->q=p[9]; a->k=p[10]; a->v=p[11]; a->out=p[12];
        a->qb=p[13]; a->kb=p[14]; a->vb=p[15]; a->ob=p[16]; a->norm=p[17]; a->sinks=p[18];
    }
    g->embedding=data[GLOBAL];
    g->output=data[GLOBAL+1];
    g->norm=data[GLOBAL+2];
    return 0;
}

static int load(FILE *f, StoryPack *p, int gptoss, GptWeights *g) {
    GgufInfo info;
    if (header(f,&info,p,gptoss,g,NULL,NULL)) return 1;
    long tensors=info.tensors;
    unsigned align=info.alignment;
    if (gptoss) return expert_directory(f,tensors,align,g);
    if (!p) {
        printf("architecture=%s GGUF v%u tensors=%ld metadata=%ld\n",
               info.arch,info.version,tensors,info.keys);
        return 0;
    }
    if (tensors!=47 && tensors!=48) return 1;
    char names[48][128];
    long rows[48], cols[48], offsets[48];
    for (int i=0; i<tensors; i++) {
        unsigned rank, type;
        rows[i]=1;
        if (gguf_string(f,names[i],128) || fread(&rank,4,1,f)!=1 || rank<1 || rank>2 ||
            fread(cols+i,8,1,f)!=1 || (rank==2 && fread(rows+i,8,1,f)!=1) ||
            fread(&type,4,1,f)!=1 || type || fread(offsets+i,8,1,f)!=1 ||
            cols[i]<1 || cols[i]>512 || rows[i]<1 || rows[i]>512 ||
            offsets[i]<0 || offsets[i]%align) return 1;
    }
    long base=ftell(f);
    if (base<0 || fseek(f,0,SEEK_END)) return 1;
    base=(base+align-1)/align*align;
    long size=ftell(f);
    if (size<=base || size>16777216) return 1;
    char *data=mmap(NULL,size,PROT_READ,MAP_PRIVATE,fileno(f),0);
    if (data==MAP_FAILED) return 1;
    int bad=0;
    for (int i=0; i<tensors && !bad; i++) {
        bad=offsets[i]>size-base-rows[i]*cols[i]*4 ||
            story_tensor(p,names[i],data+base+offsets[i],rows[i],cols[i],0);
    }
    if (!bad) bad=story_finish(p);
    munmap(data,size);
    return bad;
}

static int read_gguf(const char *path, StoryPack *pack, int gptoss, GptWeights *g) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    int rc=load(f,pack,gptoss,g);
    fclose(f);
    if (rc && gptoss) fprintf(stderr,"Cannot load %s as GPT-OSS 20B. Expected a complete MXFP4 GGUF with BF16 or Q8_0 dense weights.\n",path);
    return rc;
}

int gguf(const char *path, StoryPack *pack) {
    return read_gguf(path,pack,0,NULL);
}

int inspect_gptoss(const char *path) {
    return read_gguf(path,NULL,1,NULL);
}

int gpt_open(const char *path, GptWeights *weights) {
    memset(weights,0,sizeof(*weights));
    return read_gguf(path,NULL,1,weights);
}

void gpt_close(GptWeights *weights) {
    free(weights->expanded);
    if (weights->mapping) munmap(weights->mapping,weights->size);
    memset(weights,0,sizeof(*weights));
}
