// Exercise GGUF binding and resume state with a tiny, uneven head.
#include "../src/train/fhead.h"
#include "../src/models/qwen4.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int workers;
void q_parallel(ParallelFn fn,void *data) {
    for (int i=0;i<workers;i++) fn(data,i,workers);
}

static int check(const char *file) {
    unsigned char model[533]={9,42,21};
    FlashShape shape={.vocab=33,.width=7};
    Flash m={.shape=&shape,.map=model,.size=sizeof(model)};
    workers=3;
    FlashHead *a=fhead_create(&m);
    if (!a) return 1;
    int n=(shape.vocab+shape.width)*HEAD_RANK;
    float x[7]={1},logits[33]={0};
    fhead_add(a,x,logits);
    for (int i=0;i<33;i++) if (logits[i]!=0) return 1;
    a->data=17; a->epochs=2; a->steps=4;
    a->values[0]=3;
    a->values[(7+10)*HEAD_RANK]=2;
    a->values[n+1]=-2;
    a->values[2*n+2]=4;
    if (fhead_write(file,a) || !fhead_write(file,a)) return 1;
    struct stat st;
    if (stat(file,&st) || (st.st_mode&077)) return 1;
    for (workers=1;workers<=16;workers++) {
        FlashHead *b=fhead_read(file,&m);
        if (!b || memcmp(b,a,st.st_size)) return 1;
        free(b);
    }
    workers=5;
    fhead_add(a,x,logits);
    for (int i=0;i<33;i++) if (logits[i]!=(i==10 ? 6 : 0)) return 1;
    model[532]++;
    if (fhead_read(file,&m)) return 1;
    model[532]--;
    shape.vocab--;
    shape.width++;
    if (fhead_read(file,&m)) return 1;
    shape.vocab++;
    shape.width--;
    FILE *f=fopen(file,"ab");
    if (!f || fputc(0,f)==EOF || fclose(f) || fhead_read(file,&m)) return 1;
    if (truncate(file,st.st_size)) return 1;
    f=fopen(file,"r+b");
    if (!f || fseek(f,sizeof(*a),SEEK_SET) || fputc(1,f)==EOF || fclose(f) ||
        fhead_read(file,&m)) return 1;
    if (truncate(file,4) || fhead_read(file,&m)) return 1;
    if (unlink(file)) return 1;
    a->values[2*n]=-1;
    if (!fhead_write(file,a)) return 1;
    a->values[2*n]=0;
    a->values[0]=NAN;
    if (!fhead_write(file,a)) return 1;
    free(a);
    return 0;
}

int main(void) {
    char dir[]="/tmp/cfllm-head.XXXXXX",path[128];
    if (!mkdtemp(dir)) return 1;
    snprintf(path,sizeof(path),"%s/student.adapter",dir);
    int rc=check(path);
    unlink(path);
    rmdir(dir);
    if (!rc) puts("Flash adapter binding, projection, checksum and optimizer state passed");
    return rc;
}
