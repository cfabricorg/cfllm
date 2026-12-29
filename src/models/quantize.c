// Convert complete GGUF files once. Copy metadata and untouched tensors
// verbatim, then rebuild the aligned tensor offsets for the new row sizes.
#include "gguf.h"
#include "../kernels/ggml.h"
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
    long version,file_type;
} Metadata;

static int capture(FILE *f,const char *name,unsigned kind,void *arg) {
    Metadata *m=arg;
    if (!strcmp(name,"split.count")) {
        unsigned short count;
        return kind==2 && fread(&count,2,1,f)==1 && count==1 ? 1 : -1;
    }
    long *field=!strcmp(name,"general.quantization_version") ? &m->version :
                !strcmp(name,"general.file_type") ? &m->file_type : NULL;
    if (!field) return 0;
    if (kind!=4 || *field || (*field=ftell(f))<0) return -1;
    return 0;
}

typedef struct {
    GgufTensor t;
    long bytes,position,offset;
    unsigned target;
} Tensor;

static int by_name(const void *a,const void *b) {
    return strcmp(((const Tensor *)a)->t.name,((const Tensor *)b)->t.name);
}

static int by_offset(const void *a,const void *b) {
    long x=((const Tensor *)a)->t.offset,y=((const Tensor *)b)->t.offset;
    return x<y ? -1 : x>y;
}

static int matrix(const GgufTensor *t) {
    size_t n=strlen(t->name);
    return t->rank>=2 && !(t->dim[0]%256) && n>=7 && !strcmp(t->name+n-7,".weight") &&
           !strstr(t->name,"norm") && !strstr(t->name,"gate_inp");
}

static int key(FILE *out,const char *name,unsigned value,long pos) {
    if (pos) {
        if (fseek(out,pos,SEEK_SET)) return 1;
    } else {
        long len=strlen(name);
        unsigned kind=4;
        if (fwrite(&len,8,1,out)!=1 || fwrite(name,1,len,out)!=len || fwrite(&kind,4,1,out)!=1) return 1;
    }
    return fwrite(&value,4,1,out)!=1;
}

typedef struct {
    const unsigned char *src;
    unsigned char *dst;
    int type,target,count,bad;
} Job;

static void *convert(void *arg) {
    Job *j=arg;
    float x[256];
    int in=gg_row_bytes(j->type,256),out=gg_row_bytes(j->target,256);
    for (int i=0;i<j->count;i++) {
        const unsigned char *p=j->src+i*in;
        if (j->type==GG_F32) memcpy(x,p,sizeof(x));
        else if (gg_unpack(p,j->type,x,256)) { j->bad=1; break; }
        if (gg_pack_k(x,j->target,j->dst+i*out)) { j->bad=1; break; }
    }
    return NULL;
}

enum { CHUNK=65536, THREADS=8 };
static int emit(FILE *out,const unsigned char *src,const Tensor *e,unsigned char *buf) {
    if (e->t.type==e->target) return fwrite(src,1,e->bytes,out)!=e->bytes;
    int in=gg_row_bytes(e->t.type,256),size=gg_row_bytes(e->target,256);
    long left=e->bytes/in;
    while (left) {
        int n=left>CHUNK ? CHUNK : left;
        int workers=n<2048 ? 1 : THREADS;
        Job jobs[THREADS];
        pthread_t threads[THREADS];
        int started=0;
        for (int i=0;i<workers;i++) {
            int start=n*i/workers,end=n*(i+1)/workers;
            jobs[i]=(Job){src+start*in,buf+start*size,e->t.type,e->target,end-start,0};
            if (i+1<workers && !pthread_create(&threads[started],NULL,convert,jobs+i)) started++;
            else convert(jobs+i);
        }
        for (int i=0;i<started;i++) pthread_join(threads[i],NULL);
        for (int i=0;i<workers;i++) if (jobs[i].bad) return 1;
        if (fwrite(buf,size,n,out)!=n) return 1;
        left-=n;
        src+=in*n;
    }
    return 0;
}

static int write_model(FILE *out,const unsigned char *file,long directory,long base,
                       const GgufInfo *info,Metadata *m,Tensor *list,int type) {
    long keys=info->keys+!m->version+!m->file_type;
    unsigned ft=type==GG_Q4_K ? 14 : 18;
    if (keys>100000 || fwrite(file,1,16,out)!=16 || fwrite(&keys,8,1,out)!=1 ||
        fwrite(file+24,1,directory-24,out)!=directory-24) return 1;
    if ((!m->version && key(out,"general.quantization_version",2,0)) ||
        (!m->file_type && key(out,"general.file_type",ft,0))) return 1;
    long start=ftell(out);
    if (start<0 || (m->version && key(out,NULL,2,m->version)) ||
        (m->file_type && key(out,NULL,ft,m->file_type)) || fseek(out,start,SEEK_SET)) return 1;
    for (long i=0;i<info->tensors;i++) {
        Tensor *e=list+i;
        long len=8+strlen(e->t.name)+4+8*e->t.rank;
        if (fwrite(file+e->position,1,len,out)!=len || fwrite(&e->target,4,1,out)!=1 ||
            fwrite(&e->offset,8,1,out)!=1) return 1;
    }
    start=ftell(out);
    if (start<0 || start>LONG_MAX-info->alignment) return 1;
    start+=(-start)&(info->alignment-1);
    unsigned char *buf=malloc(CHUNK*gg_row_bytes(type,256));
    if (!buf) return 1;
    int bad=0;
    for (long i=0;i<info->tensors;i++) {
        Tensor *e=list+i;
        if (e->offset>LONG_MAX-start || fseek(out,start+e->offset,SEEK_SET) ||
            emit(out,file+base+e->t.offset,e,buf)) {
            fprintf(stderr,"Cannot write or quantize %s\n",e->t.name);
            bad=1;
            break;
        }
    }
    free(buf);
    return bad;
}

static int rewrite(FILE *in,const char *dest,int type,GgufInfo *info,Metadata *m,Tensor *list) {
    long directory=ftell(in);
    if (directory<24) return 1;
    for (long i=0;i<info->tensors;i++) {
        Tensor *e=list+i;
        e->position=ftell(in);
        if (e->position<0 || gguf_tensor(in,info->alignment,&e->t)) return 1;
        e->bytes=gguf_bytes(&e->t);
        if (e->bytes<=0) {
            fprintf(stderr,"Unsupported or invalid tensor %s (type %u)\n",e->t.name,e->t.type);
            return 1;
        }
    }
    long base=ftell(in);
    if (base<0 || base>LONG_MAX-info->alignment || fseek(in,0,SEEK_END)) return 1;
    base+=(-base)&(info->alignment-1);
    long size=ftell(in);
    if (size<=base) return 1;
    qsort(list,info->tensors,sizeof(Tensor),by_name);
    for (long i=1;i<info->tensors;i++) if (!by_name(list+i-1,list+i)) return 1;
    qsort(list,info->tensors,sizeof(Tensor),by_offset);
    long last=0,total=0,changed=0;
    for (long i=0;i<info->tensors;i++) {
        Tensor *e=list+i;
        if (e->t.offset<last || e->t.offset>size-base-e->bytes) return 1;
        last=e->t.offset+e->bytes;
        e->target=matrix(&e->t) ? type : e->t.type;
        GgufTensor t=e->t;
        t.type=e->target;
        long bytes=gguf_bytes(&t);
        if (bytes<=0 || total>LONG_MAX-info->alignment) return 1;
        e->offset=total+((-total)&(info->alignment-1));
        if (e->offset>LONG_MAX-bytes) return 1;
        total=e->offset+bytes;
        changed+=e->target!=e->t.type;
    }
    fprintf(stderr,"%s %s: %ld of %ld tensors to convert, payload %ld -> %ld bytes\n",
            info->arch,type==GG_Q4_K ? "Q4_K" : "Q6_K",changed,info->tensors,last,total);
    if (!dest) return 0;
    if (!changed) { fprintf(stderr,"No eligible weights to change\n"); return 1; }
    void *file=mmap(NULL,size,PROT_READ,MAP_PRIVATE,fileno(in),0);
    if (file==MAP_FAILED) return 1;
    FILE *out=fopen(dest,"wbx");
    int bad=1;
    if (!out) perror(dest);
    else {
        bad=write_model(out,file,directory,base,info,m,list,type);
        if (fclose(out)) bad=1;
        GgufInfo check;
        if (!bad) bad=gguf_probe(dest,&check,1);
        if (bad) unlink(dest);
    }
    munmap(file,size);
    return bad;
}

int gguf_quantize(const char *path,const char *dest,const char *format) {
    int type=!strcmp(format,"q4_k") ? GG_Q4_K : !strcmp(format,"q6_k") ? GG_Q6_K : 0;
    if (!type) { fprintf(stderr,"Expected q4_k or q6_k\n"); return 1; }
    FILE *in=fopen(path,"rb");
    if (!in) { perror(path); return 1; }
    Metadata m={0};
    GgufInfo info;
    int bad=1;
    if (!gguf_header(in,&info,capture,&m) && info.tensors && *info.arch) {
        Tensor *list=calloc(info.tensors,sizeof(Tensor));
        if (list) bad=rewrite(in,dest,type,&info,&m,list);
        free(list);
    }
    fclose(in);
    if (bad) fprintf(stderr,"Could not quantize %s\n",path);
    return bad;
}
