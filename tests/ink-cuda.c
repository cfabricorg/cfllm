// Exercise the real staging and kernel source without an NVIDIA driver.
// Emulate lanes in reverse order so lane zero can commit the final sum.
#define cuda_ink_start real_cuda_ink_start
#include "../src/kernels/cuda.c"
#undef cuda_ink_start
#include "../src/kernels/cuda/inkproj.c"

static unsigned tid;
static float partial[32];
static const float *table;
unsigned long long __cf_tid(void) { return tid; }
unsigned cf_cuda_lane(void) { return tid%32; }
float cf_cuda_from_bf16(unsigned short x) {
    union { unsigned u; float f; } f;
    f.u=(unsigned)x<<16;
    return f.f;
}
float cf_cuda_shuffle_index(float entry,unsigned lane) {
    if (lane>=32 || entry!=table[tid%32]) abort();
    return table[lane];
}
float cf_cuda_warp_sum(float x) {
    partial[tid%32]=x;
    if (tid%32) return 0;
    for (int d=16;d;d/=2) for (int i=0;i<d;i++) partial[i]+=partial[i+d];
    return partial[0];
}

static int stage,waits;
static int simulate(void *fn,unsigned blocks,unsigned gy,unsigned gz,unsigned threads,
                    unsigned by,unsigned bz,unsigned shared,void *stream,void **params,void **extra) {
    if (stage!=1 || threads!=128 || stream!=WORKER_STREAM || gy!=1 || gz!=1 || by!=1 || bz!=1 || shared || extra) abort();
    unsigned long *a=*(unsigned long **)params[0];
    const unsigned long *g=(const unsigned long *)a[0],*slot=g;
    if (blocks!=(a[3]+3)/4) abort();
    for (unsigned r=0;r<blocks*4;r++) {
        if (r<a[3]) {
            while (r>=slot[0]) slot+=4;
            table=(const float *)slot[1];
        }
        for (int i=31;i>=0;i--) {
            tid=r*32+i;
            inkproj(g,(const float *)a[1],(float *)a[2],a[3],a[4]);
        }
    }
    stage=2;
    return 0;
}

static int send_inputs(unsigned long device,const void *src,size_t bytes,void *stream) {
    if (stage || stream!=WORKER_STREAM) abort();
    memcpy((void *)device,src,bytes);
    stage=1;
    return 0;
}
static int read_outputs(void *dst,unsigned long device,size_t bytes,void *stream) {
    if (stage!=2 || stream!=WORKER_STREAM) abort();
    memcpy(dst,(void *)device,bytes);
    stage=3;
    return 0;
}
static int finish_group(void *stream) {
    if (!stream) return 0;
    if (stage!=3 || stream!=WORKER_STREAM) abort();
    waits++;
    stage=0;
    return 0;
}
static int activate(void *context) { return 0; }
static int allocate(unsigned long *p,size_t bytes) { *p=(unsigned long)malloc(bytes); return !*p; }
static int copy_weight(unsigned long device,const void *src,size_t bytes) {
    memcpy((void *)device,src,bytes);
    return 0;
}
static int memory_info(size_t *available,size_t *total) {
    *available=*total=5ULL<<30;
    return 0;
}
int cuda_ink_start(void) {
    current=activate;
    alloc_device=allocate;
    upload=copy_weight;
    ink_memory=memory_info;
    ink_send=send_inputs;
    ink_recv=read_outputs;
    sync_stream=finish_group;
    launch=simulate;
    ink_host=calloc(1,sizeof(InkStage));
    return !ink_host || allocate(&ink_device,sizeof(InkStage));
}
