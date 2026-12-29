// Execute the actual gfx1030 projection words on the CPU. Only the emitted
// instruction subset is supported. This checks addresses, masks and math,
// not scheduling hazards or the runtime loader.
#define cfllm_hip_init real_hip_init
#include "../src/kernels/hip.c"
#undef cfllm_hip_init
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef union { unsigned u; float f; } Reg;

static unsigned word(int pc) {
    unsigned x;
    if (pc<0 || pc>=1024) abort();
    memcpy(&x,hip_object+4096+pc*4,4);
    return x;
}

static uintptr_t address(unsigned *s,int pair) {
    return s[pair]+((uintptr_t)s[pair+1]<<32);
}

static unsigned weights_read, outputs_written;

static int wave(HipGroup *g,unsigned block,unsigned first) {
    unsigned s[128]={0};
    Reg v[24][32]={0};
    s[2]=block;
    s[126]=~0u;
    for (int i=0;i<32;i++) v[0][i].u=first+i;
    int pc=0,cc=0;
    for (int cycles=0;cycles<100000;cycles++) {
        unsigned op=word(pc++), code=op>>16, a=op&255, b=(op>>8)&255, dst=(op>>16)&127;
        if (code==0xbf81) return 0;
        if (code==0xbf8c || code==0xbbfd) continue;
        if (code==0xbf82 || code==0xbf84 || code==0xbf85) {
            if (code==0xbf82 || cc==(code==0xbf85)) pc+=(short)op;
        } else if (op==0xf40c0200 || op==0xf4080100) {
            unsigned arg=word(pc++)>>25;
            unsigned offset=arg==125 ? 0 : s[arg];
            unsigned size=op==0xf40c0200 ? 32 : 16;
            if (offset+size>sizeof(HipGroup)) abort();
            memcpy(s+((op>>6)&127),(char *)g+offset,size);
        } else if (code==0x7e06) {
            s[3]=v[0][0].u;
        } else if ((op>>24)==0xbe) {
            if (b==4) memcpy(s+dst,s+a,8);
            else if (b==3) s[dst]=a>=128 ? a-128 : s[a];
            else if (b==60) { s[dst]=s[126]; s[126]&=s[a]; }
            else abort();
        } else if ((op>>24)==0xbf) {
            unsigned x=s[a], y=b==255 ? word(pc++) : b>=128 ? b-128 : s[b];
            if (code==0xbf06) cc=x==y;
            else if (code==0xbf09) cc=x>=y;
            else if (code==0xbf0a) cc=x<y;
            else if (code==0xbf0b) cc=x<=y;
            else abort();
        } else if ((op>>24)>=0x80 && (op>>24)<=0x93) {
            unsigned x=s[a], y=b==255 ? word(pc++) : b>=128 ? b-128 : s[b];
            unsigned kind=op>>23;
            if (kind==0x100 || kind==0x104) {
                uint64_t z=(uint64_t)x+y+(kind==0x104 && cc);
                s[dst]=z;
                cc=z>>32;
            } else if (kind==0x101) { s[dst]=x-y; cc=x>=y; }
            else if (kind==0x10e) s[dst]=x&y;
            else if (kind==0x11e) s[dst]=x<<y;
            else if (kind==0x120) s[dst]=x>>y;
            else if (kind==0x126) s[dst]=x*y;
            else abort();
        } else if ((op>>24)==0xdc) {
            unsigned spec=word(pc++);
            uintptr_t base=address(s,(spec>>16)&127);
            for (int i=0;i<32;i++) if (s[126]&(1u<<i)) {
                uintptr_t p=base+v[spec&255][i].u+(op&4095);
                if (code==0xdc70) {
                    if (p<(uintptr_t)g->out || p>=(uintptr_t)(g->out+8*248320)) abort();
                    outputs_written++;
                    memcpy((void *)p,&v[(spec>>8)&255][i],4);
                } else if (code==0xdc28) {
                    int valid=0;
                    for (int m=0;m<g->count;m++) {
                        uintptr_t start=(uintptr_t)g->matrix[m].weights;
                        unsigned stride=(g->matrix[m].offset>>31) ? 68 : 80;
                        size_t size=g->batch ? 2*g->matrix[m].rows*g->cols :
                            128+g->matrix[m].rows*(g->cols/128)*stride;
                        if (p>=start && p+2<=start+size) valid=1;
                    }
                    if (!valid) abort();
                    weights_read++;
                    v[spec>>24][i].u=*(const unsigned short *)p;
                } else if (code==0xdc30) {
                    int table=0;
                    if (!g->batch) for (unsigned m=0;m<g->count;m++) {
                        uintptr_t start=(uintptr_t)g->matrix[m].weights;
                        if (p>=start && p+4<=start+128) table=1;
                    }
                    if (!table && (p<(uintptr_t)g->x || p>=(uintptr_t)(g->x+(g->input_rows ? 8 : g->batch ? g->batch : 1)*g->cols))) abort();
                    memcpy(&v[spec>>24][i],(void *)p,4);
                } else abort();
            }
        } else if ((op>>24)==0x06 && a==0xfa) {
            unsigned spec=word(pc++), mask=(spec>>8)&15;
            unsigned reg=(op>>17)&127;
            if ((spec&0xfffff000)!=0xff016000 || (spec&255)!=reg ||
                ((op>>9)&255)!=reg || s[126]!=0xffffffffu) abort();
            // Both lanes consume the original pair before either is overwritten.
            for (int i=0;i<32;i++) if (!(i&mask)) {
                float sum=v[reg][i].f+v[reg][i^mask].f;
                v[reg][i].f=v[reg][i^mask].f=sum;
            }
        } else if (code==0xdacc) {
            unsigned spec=word(pc++);
            for (int i=0;i<32;i++)
                v[spec>>24][i]=v[(spec>>8)&255][v[spec&255][i].u/4];
        } else if (code==0x7d88 || code==0x7d84) {
            s[106]=0;
            for (int i=0;i<32;i++)
                if (code==0x7d88 ? s[a]>v[b/2][i].u : !v[b/2][i].u) s[106]|=1u<<i;
        } else {
            for (int i=0;i<32;i++) if (s[126]&(1u<<i)) {
                Reg *d=&v[(op>>17)&127][i], *src=&v[(op>>9)&255][i];
                if ((op>>24)==0x2c) d->u=src->u>>(a-128);
                else if ((op>>24)==0x10) d->f=v[a][i].f*src->f;
                else if ((op>>24)==0x36) d->u=src->u&(a-128);
                else if ((op>>24)==0x34) d->u=src->u<<(a-128);
                else if ((op>>24)==0x3a) d->u=src->u^(a-128);
                else if ((op>>24)==0x7e) d->u=0;
                else if ((op>>24)==0x56) d->f=fmaf(v[a][i].f,src->f,d->f);
                else if ((op>>24)==0x06) d->f=v[a][i].f+src->f;
                else { fprintf(stderr,"Unknown opcode %08x at %d\n",op,pc-1); abort(); }
            }
        }
    }
    return 1;
}

// Keep the production worker, cache, launch arguments and staging logic.
// Replace only the runtime calls, including one wait after the readback.
static int stage,uploads;
static int simulate(void *fn,unsigned blocks,unsigned gy,unsigned gz,unsigned threads,
                    unsigned by,unsigned bz,unsigned shared,void *stream,void **params,void **extra) {
    if (stage!=1 || gy!=1 || gz!=1 || threads!=128 || by!=1 || bz!=1 || shared || extra) abort();
    HipGroup *g=params[0];
    unsigned rows=0;
    for (unsigned i=0;i<g->count;i++) rows+=g->matrix[i].rows;
    weights_read=outputs_written=0;
    for (unsigned block=0;block<blocks;block++)
        for (unsigned first=0;first<128;first+=32)
            if (wave(g,block,first)) abort();
    if ((g->batch && weights_read!=rows*g->cols*((g->batch+3)/4)) || outputs_written!=rows*(g->batch ? g->batch : 1)) {
        fprintf(stderr,"Unexpected weight loads %u or output stores %u\n",weights_read,outputs_written);
        abort();
    }
    stage=2;
    return 0;
}

static int allocate(void **p,size_t size) { *p=malloc(size); return !*p; }
static int release(void *p) { free(p); return 0; }
static int pinned(void **p,size_t size,unsigned flags) { return allocate(p,size); }
static int select_device(int i) { return i; }
static int stream_create(void **p,unsigned flags) { *p=&stage; return flags!=1; }
static int stream_destroy(void *p) { return 0; }
static int upload(void *p,const void *src,size_t bytes,int kind) {
    if (stage || kind!=TO_DEVICE) abort();
    __atomic_fetch_add(&uploads,1,__ATOMIC_RELAXED);
    memcpy(p,src,bytes);
    return 0;
}
static int transfer(void *p,const void *src,size_t bytes,int kind,void *stream) {
    if (stream!=&stage || stage!=(kind==TO_DEVICE ? 0 : 2)) abort();
    memcpy(p,src,bytes);
    stage++;
    return 0;
}
static int sync_stream(void *stream) {
    if (stream!=&stage || stage!=3) abort();
    stage=0;
    return 0;
}
static int checked(int n,const float *x,const CudaOutput *ops,int count) {
    int before=uploads;
    int rc=hip_project(n,x,ops,count);
    if (stage || uploads-before!=(n==1 ? count : 0)) abort();
    return rc;
}
HipProject cfllm_hip_init(void) {
    if (!hip_object) {
        fprintf(stderr,"No compatible gfx1030 projection object. Rebuild CFabric with indexed projection support.\n");
#ifdef INK_WAVE
        return NULL;
#else
        exit(77);
#endif
    }
    set_device=select_device;
    device_alloc=allocate;
    device_free=release;
    host_alloc=pinned;
    host_free=release;
    new_stream=stream_create;
    drop_stream=stream_destroy;
    wait_stream=sync_stream;
    copy_sync=upload;
    copy_async=transfer;
    dispatch=simulate;
#ifdef INK_WAVE
    hip_budget=3ULL<<30;
    expert_capacity=getenv("CFLLM_TEST_MIXED") ? 8ULL<<20 : 4ULL<<30;
#else
    hip_budget=1ULL<<30;
#endif
    if (pthread_key_create(&hip_key,hip_release)) return NULL;
#ifdef INK_WAVE
    return hip_project;
#else
    return checked;
#endif
}
