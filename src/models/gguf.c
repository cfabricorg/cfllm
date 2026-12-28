#include "gptoss.h"
#include "formats.h"
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int read_string(FILE *f, char *s, long cap) {
    long n;
    if (fread(&n,8,1,f)!=1 || n<0 || n>=cap || fread(s,1,n,f)!=n || memchr(s,0,n)) return 1;
    s[n]=0;
    return 0;
}

static int skip(FILE *f, unsigned type, long count) {
    int sizes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type>=13 || count<0 || count>16000000 || type==9) return 1;
    if (type!=8) return fseek(f,count*sizes[type],SEEK_CUR);
    // Keep tokenizer strings in the stdio read buffer. Seeking for each
    // short token or merge can discard the rest of the buffered page.
    unsigned char scratch[256];
    for (long i=0; i<count; i++) {
        long n;
        if (fread(&n,8,1,f)!=1 || n<0 || n>16777216) return 1;
        if (n>sizeof(scratch)) {
            // Read the last byte too, since a seek can pass EOF.
            if (fseek(f,n-1,SEEK_CUR)) return 1;
            n=1;
        }
        if (fread(scratch,1,n,f)!=n) return 1;
    }
    return 0;
}

static int metadata(FILE *f, StoryPack *p, long count, unsigned *alignment, int gptoss, GptWeights *g) {
    char key[512], arch[128]="";
    int tokens=0, scores=0;
    for (long i=0; i<count; i++) {
        unsigned type;
        if (read_string(f,key,sizeof(key)) || fread(&type,4,1,f)!=1) return 1;
        if (!strcmp(key,"general.architecture")) {
            if (type!=8 || read_string(f,arch,sizeof(arch))) return 1;
        } else if (!strcmp(key,"general.alignment")) {
            if (type!=4 || fread(alignment,4,1,f)!=1 || !*alignment ||
                *alignment>65536 || (*alignment & (*alignment-1))) return 1;
        } else if (type==9) {
            long n;
            if (fread(&type,4,1,f)!=1 || fread(&n,8,1,f)!=1) return 1;
            if (g && !strcmp(key,"tokenizer.ggml.tokens")) {
                if (type!=8 || n!=201088) return 1;
                g->tokens_offset=ftell(f);
            }
            if (p && !strcmp(key,"tokenizer.ggml.tokens")) {
                if (type!=8 || n!=512) return 1;
                for (int j=0; j<512; j++) {
                    char word[64];
                    if (read_string(f,word,sizeof(word))) return 1;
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
    if (gptoss) return strcmp(arch,"gptoss")!=0;
    if (!p) printf("architecture=%s ",arch);
    else if (!tokens || !scores || strcmp(arch,"llama")) return 1;
    return 0;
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
    long offsets[TOTAL], sizes[TOTAL];
    if (tensors!=TOTAL || (g && g->tokens_offset<=0)) return 1;
    memset(sizes,0,sizeof(sizes));
    for (long i=0; i<tensors; i++) {
        char name[256];
        unsigned rank, type;
        long dims[4], offset;
        if (read_string(f,name,sizeof(name)) || fread(&rank,4,1,f)!=1 || !rank || rank>4 ||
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
            j=0;
            stop=PER_LAYER;
        }
        while (j<stop && strcmp(suffix,fields[j].name)) j++;
        if (j==stop) return 1;
        const GptField *d=fields+j;
        int idx=j<PER_LAYER ? layer*PER_LAYER+j : GLOBAL+j-PER_LAYER;
        if (sizes[idx] || type!=d->type || rank!=(d->z ? 3 : d->y ? 2 : 1) ||
            dims[0]!=d->x || (d->y && dims[1]!=d->y) || (d->z && dims[2]!=d->z)) return 1;
        offsets[idx]=offset;
        sizes[idx]=type==39 ? GPT_ROW*GPT_WIDTH*GPT_EXPERTS :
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
        printf("GPT-OSS 20B layers=24 experts=32 MXFP4 tensors=72 expert_bytes=%ld\n",72*sizes[0]);
        return 0;
    }
    void *map=mmap(NULL,end,PROT_READ,MAP_PRIVATE,fileno(f),0);
    if (map==MAP_FAILED) return 1;
    g->mapping=map;
    g->size=end;
    for (int l=0;l<GPT_LAYERS;l++) {
        const void *p[PER_LAYER];
        for (int j=0;j<PER_LAYER;j++) p[j]=(const char *)map+base+offsets[l*PER_LAYER+j];
        GptMoe *m=&g->layers[l];
        m->gate=p[0]; m->up=p[1]; m->down=p[2];
        m->gate_bias=p[3]; m->up_bias=p[4]; m->down_bias=p[5];
        m->router=p[6]; m->router_bias=p[7]; m->norm=p[8];
        GptAttention *a=&g->attn[l];
        a->q=p[9]; a->k=p[10]; a->v=p[11]; a->out=p[12];
        a->qb=p[13]; a->kb=p[14]; a->vb=p[15]; a->ob=p[16]; a->norm=p[17]; a->sinks=p[18];
    }
    const char *data=(const char *)map+base;
    g->embedding=(const void *)(data+offsets[GLOBAL]);
    g->output=(const void *)(data+offsets[GLOBAL+1]);
    g->norm=(const void *)(data+offsets[GLOBAL+2]);
    return 0;
}

static int load(FILE *f, StoryPack *p, int gptoss, GptWeights *g) {
    unsigned magic, version, align=32;
    long tensors, keys;
    if (fread(&magic,4,1,f)!=1 || magic!=0x46554747 || fread(&version,4,1,f)!=1 ||
        version<2 || version>3 || fread(&tensors,8,1,f)!=1 || fread(&keys,8,1,f)!=1 ||
        keys<0 || keys>100000 || tensors<0 || tensors>1000000 ||
        metadata(f,p,keys,&align,gptoss,g)) return 1;
    if (gptoss) return expert_directory(f,tensors,align,g);
    if (!p) {
        printf("GGUF v%u tensors=%ld metadata=%ld\n",version,tensors,keys);
        return 0;
    }
    if (tensors!=47 && tensors!=48) return 1;
    char names[48][128];
    long rows[48], cols[48], offsets[48];
    for (int i=0; i<tensors; i++) {
        unsigned rank, type;
        rows[i]=1;
        if (read_string(f,names[i],128) || fread(&rank,4,1,f)!=1 || rank<1 || rank>2 ||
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
    if (weights->mapping) munmap(weights->mapping,weights->size);
    memset(weights,0,sizeof(*weights));
}
