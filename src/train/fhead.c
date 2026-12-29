// A Flash GGUF contains both the frozen model and the tokenizer.
// Bind an adapter to both, even when two snapshots have the same shape.
#include "fhead.h"
#include "lora.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int params(const FlashHead *h) {
    return (h->rows+h->cols)*HEAD_RANK;
}

static size_t bytes(const FlashHead *h) {
    return sizeof(*h)+3*sizeof(float)*params(h);
}

static HeadId checksum(const FlashHead *h) {
    HeadId id=head_hash(HEAD_SEED,h,offsetof(FlashHead,checksum));
    return head_hash(id,h->values,3*sizeof(float)*params(h));
}

static int valid(const FlashHead *h) {
    if (memcmp(h->format,"CFFLOUT1",8) || h->rank!=HEAD_RANK || h->reserved ||
        !h->base || !h->data || !h->epochs || h->epochs>FHEAD_MAX_EPOCHS ||
        h->steps<h->epochs || h->steps%h->epochs) return 0;
    int n=params(h);
    for (int i=0;i<3*n;i++)
        if (!isfinite(h->values[i]) || (i>=2*n && h->values[i]<0)) return 0;
    return 1;
}

// All allocations and read lengths come from the supported GGUF shape,
// including when the supplied adapter header is truncated or corrupt.
static FlashHead *allocate(const FlashShape *p) {
    FlashHead shape={.rows=p->vocab,.cols=p->width,.rank=HEAD_RANK};
    FlashHead *h=calloc(1,bytes(&shape));
    if (h) *h=shape;
    return h;
}

FlashHead *fhead_create(const Flash *m) {
    FlashHead *h=allocate(m->shape);
    if (!h) return NULL;
    memcpy(h->format,"CFFLOUT1",8);
    h->base=head_shard(HEAD_SEED,m->map,m->size);
    head_init(h->values,h->cols);
    return h;
}

FlashHead *fhead_read(const char *path,const Flash *m) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return NULL; }
    FlashHead *h=allocate(m->shape);
    size_t size=h ? bytes(h) : 0;
    int bad=!h || fread(h,1,size,f)!=size || fgetc(f)!=EOF || ferror(f) ||
            h->rows!=m->shape->vocab || h->cols!=m->shape->width ||
            !valid(h) || checksum(h)!=h->checksum ||
            h->base!=head_shard(HEAD_SEED,m->map,m->size);
    if (fclose(f) || bad) {
        fprintf(stderr,"Invalid Flash adapter or different base GGUF\n");
        free(h);
        return NULL;
    }
    return h;
}

int fhead_write(const char *path,FlashHead *h) {
    if (!valid(h)) return 1;
    h->checksum=checksum(h);
    int fd=open(path,O_WRONLY|O_CREAT|O_EXCL,0600);
    if (fd<0) { perror(path); return 1; }
    FILE *f=fdopen(fd,"wb");
    int bad=!f || fwrite(h,bytes(h),1,f)!=1;
    if (f) bad|=fclose(f)!=0;
    else close(fd);
    if (bad) {
        fprintf(stderr,"Cannot save Flash adapter\n");
        unlink(path);
    }
    return bad;
}

void fhead_add(const FlashHead *h,const float *hidden,float *logits) {
    float z[HEAD_RANK];
    cf_lora_add(hidden,h->values,z,logits,h->rows,h->cols,HEAD_RANK);
}
