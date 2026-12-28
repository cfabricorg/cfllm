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
    for (long i=0; i<count; i++) {
        long n;
        if (fread(&n,8,1,f)!=1 || n<0 || n>16777216 || fseek(f,n,SEEK_CUR)) return 1;
    }
    return 0;
}

static int metadata(FILE *f, StoryPack *p, long count, unsigned *alignment, int gptoss) {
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

// Validate the tensors used by the 20B feed-forward blocks before mapping.
static int expert_directory(FILE *f, long tensors, unsigned align, GptWeights *g) {
    const char *names[]={"gate_exps.weight","up_exps.weight","down_exps.weight",
        "gate_exps.bias","up_exps.bias","down_exps.bias","gate_inp.weight","gate_inp.bias","norm.weight"};
    long offsets[GPT_LAYERS][9], sizes[9]={0};
    unsigned seen[GPT_LAYERS]={0};
    for (long i=0; i<tensors; i++) {
        char name[256];
        unsigned rank, type;
        long dims[4], offset;
        if (read_string(f,name,sizeof(name)) || fread(&rank,4,1,f)!=1 || !rank || rank>4 ||
            fread(dims,8,rank,f)!=rank || fread(&type,4,1,f)!=1 || fread(&offset,8,1,f)!=1 ||
            offset<0 || offset%align) return 1;
        if (!strstr(name,".ffn_")) continue;
        int layer=0;
        char prefix[32];
        for (;layer<GPT_LAYERS;layer++) {
            snprintf(prefix,sizeof(prefix),"blk.%d.ffn_",layer);
            if (!strncmp(name,prefix,strlen(prefix))) break;
        }
        if (layer==GPT_LAYERS) return 1;
        int j=0;
        while (j<9 && strcmp(name+strlen(prefix),names[j])) j++;
        if (j==9 || (seen[layer] & (1u<<j))) return 1;
        seen[layer] |= 1u<<j;
        offsets[layer][j]=offset;
        if (j<3) {
            if (type!=39 || rank!=3 || dims[0]!=GPT_WIDTH || dims[1]!=GPT_WIDTH ||
                dims[2]!=GPT_EXPERTS) return 1;
            sizes[j]=GPT_ROW*GPT_WIDTH*GPT_EXPERTS;
        } else {
            if (type || rank!=(j<7 ? 2 : 1) || dims[0]!=(j==7 ? GPT_EXPERTS : GPT_WIDTH) ||
                (rank==2 && dims[1]!=GPT_EXPERTS)) return 1;
            sizes[j]=4*dims[0]*(rank==2 ? GPT_EXPERTS : 1);
        }
    }
    long pos=ftell(f);
    if (pos<0 || fseek(f,0,SEEK_END)) return 1;
    long base=(pos+align-1)/align*align;
    long end=ftell(f);
    if (end<base) return 1;
    for (int l=0;l<GPT_LAYERS;l++) {
        if (seen[l]!=511) return 1;
        for (int j=0;j<9;j++) if (offsets[l][j]>end-base-sizes[j]) return 1;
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
        const void *p[9];
        for (int j=0;j<9;j++) p[j]=(const char *)map+base+offsets[l][j];
        GptMoe *m=&g->layers[l];
        m->gate=p[0]; m->up=p[1]; m->down=p[2];
        m->gate_bias=p[3]; m->up_bias=p[4]; m->down_bias=p[5];
        m->router=p[6]; m->router_bias=p[7]; m->norm=p[8];
    }
    return 0;
}

static int load(FILE *f, StoryPack *p, int gptoss, GptWeights *g) {
    unsigned magic, version, align=32;
    long tensors, keys;
    if (fread(&magic,4,1,f)!=1 || magic!=0x46554747 || fread(&version,4,1,f)!=1 ||
        version<2 || version>3 || fread(&tensors,8,1,f)!=1 || fread(&keys,8,1,f)!=1 ||
        keys<0 || keys>100000 || tensors<0 || tensors>1000000 ||
        metadata(f,p,keys,&align,gptoss)) return 1;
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
