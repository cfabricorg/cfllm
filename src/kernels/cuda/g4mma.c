#include "scratch.h"

// One warp owns eight output channels for the entire prompt tile.
// Reuse each decoded B fragment across two or four 16-token A tiles.
// Each A tile occupies 16*cols half values packed two per word.
#define CODE(x) (cf_cuda_uint_as_float(0x4b000000u|(x))-8388608.0f)
#define PAIR(a,b) ((unsigned long)(a)|((unsigned long)(b)<<32))
// Read two packed FP16 pairs as 64 raw bits.
#define LOAD(p,i) cf_cuda_load_f32x2((const float *)((p)+(i)))
#define FRAG(p,i) LOAD(p,(i)*128), LOAD(p,(i)*128+64)
#ifdef GG_LONG
#define MMA(i,lo,hi) do { \
    unsigned long bpair=PAIR(lo,hi); \
    cf_cuda_mma_accum_f16(FRAG(x,i),bpair); \
    cf_cuda_mma_f16(acc,FRAG(x+8*cols,i),bpair); \
    cf_cuda_mma_f16(acc2,FRAG(x+16*cols,i),bpair); \
    if (n>48) cf_cuda_mma_f16(acc3,FRAG(x+24*cols,i),bpair); \
} while (0)
#else
#define MMA(i,lo,hi) do { \
    unsigned long bpair=PAIR(lo,hi); \
    cf_cuda_mma_accum_f16(FRAG(x,i),bpair); \
    if (n>16) cf_cuda_mma_f16(acc,FRAG(x+8*cols,i),bpair); \
} while (0)
#endif
#define U16(p) (*(const unsigned short *)(p))

void g4mma(const unsigned char *w,const unsigned *x,float *out,unsigned rows,unsigned cols,unsigned n) {
    unsigned warp=__cf_tid()/32,lane=cf_cuda_lane();
    unsigned base=warp*8, row=base+lane/4, i=lane%4*2;
    x+=2*lane;
#ifdef GG_LONG
    // Up to 128 threads. Each lane owns three disjoint accumulator
    // fragments in shared memory alongside the register accumulator.
    float *acc=(float *)SHARED_FLOATS(3*128*4)+cf_cuda_thread()*4;
    float *acc2=acc+128*4,*acc3=acc+256*4;
    acc2[0]=0; acc2[1]=0; acc2[2]=0; acc2[3]=0;
    acc3[0]=0; acc3[1]=0; acc3[2]=0; acc3[3]=0;
#else
    float acc[4];
#endif
    acc[0]=0; acc[1]=0; acc[2]=0; acc[3]=0;
    cf_cuda_mma_zero();
#ifdef GG_Q6
    w+=row*(cols/256*210);
    for (unsigned j=0;j<cols;j+=256) {
        float d=cf_cuda_from_f16(U16(w+208));
        // A 128-column half stores even and odd 16-column groups
        // separately. Keep the 0,2,4,6 then 1,3,5,7 accumulation order.
        // A six-bit code is the integer mantissa offset from 2^23.
        // Shift its origin to 32 in the same exact subtraction.
#define DECODE(q,hi,bits,shift) \
    (cf_cuda_uint_as_float(0x4b000000u|(((q)>>(shift))&15)|((((hi)>>(bits))&3)<<4))-8388640.0f)
#define SCALE(q,hi,bits,shift) cf_cuda_pack_f16(m*DECODE(q,hi,bits,shift),m*DECODE(q,hi,(bits)+8,(shift)+8))
#define PLANE(k,u,v,bits,shift) { float m=d*s[k]; MMA(k,SCALE(u,l,bits,shift),SCALE(v,r,bits,shift)); }
#define STRIPE(lo,hi,sc) do { \
    const unsigned char *p=w+(lo)+i,*h=w+(hi)+i; \
    const signed char *s=(const signed char *)(w+192)+(sc); \
    unsigned a=U16(p),b=U16(p+8),c=U16(p+32),e=U16(p+40); \
    unsigned l=U16(h),r=U16(h+8); \
    PLANE(0,a,b,0,0) \
    PLANE(2,c,e,2,0) \
    PLANE(4,a,b,4,4) \
    PLANE(6,c,e,6,4) \
} while (0)
        STRIPE(0,128,0); x+=128;
        STRIPE(16,144,1); x+=7*128;
        STRIPE(64,160,8); x+=128;
        STRIPE(80,176,9); x+=7*128;
        w+=210;
    }
#else
    w+=row*(cols/256*144);
    for (unsigned j=0;j<cols;j+=256) {
        float d=cf_cuda_from_f16(U16(w)), dm=cf_cuda_from_f16(U16(w+2));
        // A Q4_K header describes all four 64-column groups. Load it
        // once and expose the four independent code streams to the JIT.
        const unsigned *header=(const unsigned *)(w+4);
        unsigned a=header[0], b=header[1], z=header[2];
        unsigned scale=(z&0x0f0f0f0f)|((a&0xc0c0c0c0)>>2);
        unsigned mins=((z>>4)&0x0f0f0f0f)|((b&0xc0c0c0c0)>>2);
#define LO(q) cf_cuda_pack_f16(r0*CODE((q)&15)-m0,r0*CODE(((q)>>8)&15)-m0)
#define HI(q) cf_cuda_pack_f16(r1*CODE(((q)>>4)&15)-m1,r1*CODE((q)>>12)-m1)
#define GROUP(k,s,m,shift) do { \
    const unsigned char *p=w+16+i+32*(k); \
    unsigned sc=(s)>>(shift), mn=(m)>>(shift); \
    float r0=d*CODE(sc&63), r1=d*CODE((sc>>8)&63); \
    float m0=dm*CODE(mn&63), m1=dm*CODE((mn>>8)&63); \
    unsigned v0=U16(p),v1=U16(p+8),v2=U16(p+16),v3=U16(p+24); \
    MMA(0,LO(v0),LO(v1)); \
    MMA(1,LO(v2),LO(v3)); \
    MMA(2,HI(v0),HI(v1)); \
    MMA(3,HI(v2),HI(v3)); \
    x+=512; \
} while (0)
        GROUP(0,a,b,0);
        GROUP(1,a,b,16);
        GROUP(2,scale,mins,0);
        GROUP(3,scale,mins,16);
        w+=144;
    }
#endif
    unsigned token=lane/4;
    out+=token*rows+base+i;
    if (token<n) { out[0]=cf_cuda_mma_read(0); out[1]=cf_cuda_mma_read(1); }
    if (token+8<n) { out[8*rows]=cf_cuda_mma_read(2); out[8*rows+1]=cf_cuda_mma_read(3); }
    if (token+16<n) { out[16*rows]=acc[0]; out[16*rows+1]=acc[1]; }
    if (token+24<n) { out[24*rows]=acc[2]; out[24*rows+1]=acc[3]; }
#ifdef GG_LONG
    if (token+32<n) { out[32*rows]=acc2[0]; out[32*rows+1]=acc2[1]; }
    if (token+40<n) { out[40*rows]=acc2[2]; out[40*rows+1]=acc2[3]; }
    if (token+48<n) { out[48*rows]=acc3[0]; out[48*rows+1]=acc3[1]; }
    if (token+56<n) { out[56*rows]=acc3[2]; out[56*rows+1]=acc3[3]; }
#endif
}
