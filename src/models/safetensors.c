#include "formats.h"
#include "safetensors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// CFabric's libc headers omit these Linux and Darwin declarations.
extern int getpagesize(void);
#ifndef MADV_RANDOM
#define MADV_RANDOM 1
#define MADV_WILLNEED 3
extern int madvise(void *, size_t, int);
#endif

// Sparse CPU lookups borrow rows from the shard. Only change readahead
// for pages entirely inside this view, leaving shared boundaries alone.
void tensor_sparse(const Tensor *t) {
    unsigned long page=getpagesize();
    unsigned long start=(unsigned long)t->data;
    unsigned long end=(start+t->bytes)/page*page;
    start=(start+page-1)/page*page;
    if (end>start) (void)madvise((void *)start,end-start,MADV_RANDOM);
}

// Queue only the pages intersecting a validated view. Advice is optional,
// and the dispatcher still resolves every page before the GPU reads it.
void tensor_prefetch(const Tensor *t) {
    unsigned long page=getpagesize();
    unsigned long offset=(unsigned long)t->data%page;
    if (t->bytes) (void)madvise((void *)(t->data-offset),offset+t->bytes,MADV_WILLNEED);
}

// Resolve file faults on the CPU before the first dense GPU read on Thor.
void tensor_warm(const Tensor *t) {
    const volatile char *data=t->data;
    long page=getpagesize();
    for (long i=0; i<t->bytes; i+=page) (void)data[i];
    if (t->bytes) (void)data[t->bytes-1];
}

long json_integer(Json *j, size_t key) {
    if (!key || key>=j->count) return -1;
    long n=0;
    for (size_t i=j->tokens[key].start; i<j->tokens[key].end; i++) {
        int d=j->text[i]-'0';
        if (d<0 || d>9 || n>922337203685477579L) return -1;
        n=n*10+d;
    }
    return n;
}

void tensor_close(TensorFile *f) {
    if (f->data) munmap(f->data,f->size);
    json_free(&f->json);
    free(f->header);
    memset(f,0,sizeof(*f));
}

static int element_size(const char *s) {
    if (!strcmp(s,"U8") || !strcmp(s,"I8") || !strcmp(s,"F8_E4M3") ||
        !strcmp(s,"F8_E5M2") || !strcmp(s,"BOOL")) return 1;
    if (!strcmp(s,"BF16") || !strcmp(s,"F16") || !strcmp(s,"I16") || !strcmp(s,"U16")) return 2;
    if (!strcmp(s,"F32") || !strcmp(s,"I32") || !strcmp(s,"U32")) return 4;
    if (!strcmp(s,"F64") || !strcmp(s,"I64") || !strcmp(s,"U64")) return 8;
    return 0;
}

int tensor_at(TensorFile *f, size_t obj, Tensor *t) {
    Json *j=&f->json;
    char *type=json_string(j,json_get(j,obj,"dtype"));
    if (!type) return 1;
    long bytes=element_size(type);
    if (bytes) strcpy(t->dtype,type);
    free(type);
    if (!bytes) return 1;
    size_t shape=json_get(j,obj,"shape");
    if (!json_is(j,shape,'[')) return 1;
    t->rank=0;
    for (size_t i=json_first(j,shape); i; i=json_next(j,shape,i)) {
        long dim=json_integer(j,i);
        if (t->rank==8 || dim<1 || dim>f->size/bytes) return 1;
        t->shape[t->rank++]=dim;
        bytes*=dim;
    }
    size_t offsets=json_get(j,obj,"data_offsets");
    size_t first=json_first(j,offsets);
    if (!first || j->tokens[offsets].next!=first+2) return 1;
    long begin=json_integer(j,first), end=json_integer(j,first+1);
    if (begin<0 || end<begin || end>f->size-f->base || end-begin!=bytes) return 1;
    t->data=f->data+f->base+begin;
    t->bytes=bytes;
    return 0;
}

int tensor_get(TensorFile *f, const char *name, Tensor *view) {
    return tensor_at(f,json_get(&f->json,1,name),view);
}

typedef struct { long begin, end; } Span;
static int compare_span(const void *a, const void *b) {
    const Span *x=a, *y=b;
    return (x->begin>y->begin)-(x->begin<y->begin);
}

// SafeTensors permits arbitrary header order but requires a dense payload.
static int validate(TensorFile *f) {
    Json *j=&f->json;
    Span *spans=malloc(j->count*sizeof(Span));
    if (!spans) return 1;
    int bad=0;
    for (size_t k=2; k<j->count; k=j->tokens[k+1].next) {
        char *name=json_string(j,k);
        if (!name) { bad=1; break; }
        int meta=!strcmp(name,"__metadata__");
        free(name);
        if (meta) continue;
        Tensor t;
        if (tensor_at(f,k+1,&t)) { bad=1; break; }
        Span *span=spans+f->count++;
        span->begin=t.data-f->data;
        span->end=span->begin+t.bytes;
    }
    qsort(spans,f->count,sizeof(Span),compare_span);
    long pos=f->base;
    for (long i=0; i<f->count; i++) {
        if (spans[i].begin!=pos) bad=1;
        pos=spans[i].end;
    }
    free(spans);
    return bad || !f->count || pos!=f->size;
}

int tensor_open(TensorFile *f, const char *path, int index) {
    memset(f,0,sizeof(*f));
    FILE *fp=fopen(path,"rb");
    if (!fp) { perror(path); return 1; }
    long n=0;
    if (fseek(fp,0,SEEK_END) || (f->size=ftell(fp))<8 || fseek(fp,0,SEEK_SET)) goto fail;
    if (index) n=f->size;
    else {
        if (fread(&n,8,1,fp)!=1 || n>f->size-8) goto fail;
        f->base=8+n;
    }
    if (n<2 || n>33554432) goto fail;
    f->header=malloc(n+1);
    if (!f->header || fread(f->header,1,n,fp)!=n || memchr(f->header,0,n)) goto fail;
    f->header[n]=0;
    if (!json_parse(&f->json,f->header) || !json_is(&f->json,1,'{')) goto fail;
    if (!index) {
        char *data=mmap(NULL,f->size,PROT_READ,MAP_PRIVATE,fileno(fp),0);
        if (data==MAP_FAILED) goto fail;
        f->data=data;
        if (validate(f)) goto fail;
    }
    fclose(fp);
    return 0;
fail:
    fprintf(stderr,"Invalid or unsupported metadata in %s\n",path);
    fclose(fp);
    tensor_close(f);
    return 1;
}

int safetensors(const char *path, StoryPack *pack) {
    TensorFile f;
    if (tensor_open(&f,path,0)) return 1;
    int bad=0;
    if (!pack) printf("SafeTensors tensors=%ld payload=%ld bytes\n",f.count,f.size-f.base);
    else {
        Json *j=&f.json;
        for (size_t i=2; i<j->count && !bad; i=j->tokens[i+1].next) {
            char *name=json_string(j,i);
            Tensor t;
            if (strcmp(name,"__metadata__"))
                bad=tensor_at(&f,i+1,&t) || strcmp(t.dtype,"F32") || t.rank<1 || t.rank>2 ||
                    story_tensor(pack,name,t.data,t.rank==1 ? 1 : t.shape[0],t.shape[t.rank-1],1);
            free(name);
        }
        if (!bad) bad=story_finish(pack);
    }
    tensor_close(&f);
    return bad;
}
