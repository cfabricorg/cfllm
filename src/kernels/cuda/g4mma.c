#include "scratch.h"

// A warp owns eight output channels, or two sets of eight for a wide
// batch. Decode each weight fragment once for all 16-token input tiles.
// Each input tile occupies 16*cols half values packed two per word.
#define CODE(x) (cf_cuda_uint_as_float(0x4b000000u|(x))-8388608.0f)
#define PAIR(a,b) ((unsigned long)(a)|((unsigned long)(b)<<32))
#define U16(p) (*(const unsigned short *)(p))
#define LOAD(p,i) cf_cuda_load_f32x2((const float *)((p)+(i)))
#if CF_CUDA_MMA_SLOTS >= 12
#define UPDATE(j,...) cf_cuda_mma_accum_f16_at(j,__VA_ARGS__)
#define VALUE(j,i) cf_cuda_mma_read_at(j,i)
#else
#define UPDATE(j,...) cf_cuda_mma_f16(acc##j,__VA_ARGS__)
#define VALUE(j,i) acc##j[i]
#endif

#define FRAG(p,i) LOAD(p,(i)*128), LOAD(p,(i)*128+64)

#ifdef GG_LONG
#ifdef GG_CALL
// Two warps per block leave room for five or six live A tiles.
#define THREADS 64
#define FRAGMENTS 11
#define MORE(i) do { \
    unsigned long lo4=LOAD(x+32*cols,(i)*128),hi4=LOAD(x+32*cols,(i)*128+64); \
    UPDATE(8,lo4,hi4,first); \
    UPDATE(9,lo4,hi4,second); \
    if (n>80) { \
        unsigned long lo5=LOAD(x+40*cols,(i)*128),hi5=LOAD(x+40*cols,(i)*128+64); \
        UPDATE(10,lo5,hi5,first); \
        UPDATE(11,lo5,hi5,second); \
    } \
} while (0)
#else
#define THREADS 128
#define FRAGMENTS 7
#define MORE(i)
#endif
#define CHANNELS 16
#define SECOND(x) x
// Two B fragments consume the same A registers. The last A tile is
// uninitialized for 33–48 tokens. Only read it for a live fourth tile.
#define MMA(i,b0,b1) do { \
    unsigned long first=(b0),second=(b1); \
    unsigned long lo0=LOAD(x,(i)*128),hi0=LOAD(x,(i)*128+64); \
    unsigned long lo1=LOAD(x+8*cols,(i)*128),hi1=LOAD(x+8*cols,(i)*128+64); \
    unsigned long lo2=LOAD(x+16*cols,(i)*128),hi2=LOAD(x+16*cols,(i)*128+64); \
    unsigned long lo3=LOAD(LAST_TILE,(i)*128),hi3=LOAD(LAST_TILE,(i)*128+64); \
    cf_cuda_mma_accum_f16(lo0,hi0,first); \
    UPDATE(1,lo1,hi1,first); \
    UPDATE(2,lo2,hi2,first); \
    if (n>48) UPDATE(3,lo3,hi3,first); \
    UPDATE(4,lo0,hi0,second); \
    UPDATE(5,lo1,hi1,second); \
    UPDATE(6,lo2,hi2,second); \
    if (n>48) UPDATE(7,lo3,hi3,second); \
    MORE(i); \
} while (0)
#define LAST_TILE (x+(n>48 ? 24*cols : 0))
#else
#define CHANNELS 8
#define SECOND(x)
#define MMA(i,b0,b1) do { \
    unsigned long first=(b0); \
    cf_cuda_mma_accum_f16(FRAG(x,i),first); \
    if (n>16) UPDATE(1,FRAG(x+8*cols,i),first); \
} while (0)
#endif

void g4mma(const unsigned char *w,const unsigned *x,float *out,unsigned rows,unsigned cols,unsigned n) {
    unsigned warp=__cf_tid()/32,lane=cf_cuda_lane();
    unsigned base=warp*CHANNELS, row=base+lane/4, i=lane%4*2;
    x+=2*lane;
#if CF_CUDA_MMA_SLOTS >= 12
    // Each fragment is private to one lane until the final store.
#define ACC(j) cf_cuda_mma_zero_at(j)
#else
#ifdef GG_LONG
    float *acc1=(float *)SHARED_FLOATS(FRAGMENTS*THREADS*4)+cf_cuda_thread()*4;
#else
    float acc1[4];
#endif
    acc1[0]=0; acc1[1]=0; acc1[2]=0; acc1[3]=0;
#define ACC(j) float *acc##j=acc1+((j)-1)*THREADS*4; \
    acc##j[0]=0; acc##j[1]=0; acc##j[2]=0; acc##j[3]=0
#endif
#if CF_CUDA_MMA_SLOTS >= 12
    ACC(1);
#endif
#ifdef GG_LONG
    ACC(2); ACC(3); ACC(4); ACC(5); ACC(6); ACC(7);
#ifdef GG_CALL
    ACC(8); ACC(9); ACC(10); ACC(11);
#endif
#endif
    cf_cuda_mma_zero();
#ifdef GG_Q6
    unsigned stride=cols/256*210;
    w+=row*stride;
    SECOND(const unsigned char *other=w+8*stride;)
    for (unsigned j=0;j<cols;j+=256) {
        float d0=cf_cuda_from_f16(U16(w+208));
        SECOND(float d1=cf_cuda_from_f16(U16(other+208));)
        // Each 128-column half stores even and odd groups separately.
        // Shift the origin of the six-bit mantissa by 32 on subtraction.
#define DECODE(q,hi,bits,shift) \
    (cf_cuda_uint_as_float(0x4b000000u|(((q)>>(shift))&15)|((((hi)>>(bits))&3)<<4))-8388640.0f)
#define SCALE(m,q,hi,bits,shift) \
    cf_cuda_pack_f16(m*DECODE(q,hi,bits,shift),m*DECODE(q,hi,(bits)+8,(shift)+8))
#define SIX(t,u,v,bits,shift) \
    PAIR(SCALE(m##t,u##t,l##t,bits,shift),SCALE(m##t,v##t,r##t,bits,shift))
#define PLANE(k,u,v,bits,shift) do { \
    float m0=d0*s0[k]; \
    SECOND(float m1=d1*s1[k];) \
    MMA(k,SIX(0,u,v,bits,shift),SIX(1,u,v,bits,shift)); \
} while (0)
#define Q6(t,src,lo,hi,sc) \
    const unsigned char *p##t=src+(lo)+i,*h##t=src+(hi)+i; \
    const signed char *s##t=(const signed char *)(src+192)+(sc); \
    unsigned a##t=U16(p##t),b##t=U16(p##t+8),c##t=U16(p##t+32),e##t=U16(p##t+40); \
    unsigned l##t=U16(h##t),r##t=U16(h##t+8)
#define STRIPE(lo,hi,sc) do { \
    Q6(0,w,lo,hi,sc); \
    SECOND(Q6(1,other,lo,hi,sc);) \
    PLANE(0,a,b,0,0); \
    PLANE(2,c,e,2,0); \
    PLANE(4,a,b,4,4); \
    PLANE(6,c,e,6,4); \
} while (0)
        STRIPE(0,128,0); x+=128;
        STRIPE(16,144,1); x+=7*128;
        STRIPE(64,160,8); x+=128;
        STRIPE(80,176,9); x+=7*128;
        w+=210;
        SECOND(other+=210;)
    }
#else
    unsigned stride=cols/256*144;
    w+=row*stride;
    SECOND(const unsigned char *other=w+8*stride;)
    for (unsigned j=0;j<cols;j+=256) {
        // A Q4_K header describes all four 64-column groups of one row.
#define HEADER(t,src) \
    float d##t=cf_cuda_from_f16(U16(src)),dm##t=cf_cuda_from_f16(U16(src+2)); \
    const unsigned *header##t=(const unsigned *)(src+4); \
    unsigned a##t=header##t[0], b##t=header##t[1], z##t=header##t[2]; \
    unsigned scale##t=(z##t&0x0f0f0f0f)|((a##t&0xc0c0c0c0)>>2); \
    unsigned mins##t=((z##t>>4)&0x0f0f0f0f)|((b##t&0xc0c0c0c0)>>2)
        HEADER(0,w);
        SECOND(HEADER(1,other);)
#define LO(t,q) cf_cuda_pack_f16(low##t*CODE(q##t&15)-mlo##t,low##t*CODE((q##t>>8)&15)-mlo##t)
#define HI(t,q) cf_cuda_pack_f16(high##t*CODE((q##t>>4)&15)-mhi##t,high##t*CODE(q##t>>12)-mhi##t)
#define Q4(t,src,k,s,m,shift) \
    const unsigned char *p##t=src+16+i+32*(k); \
    unsigned sc##t=s##t>>(shift), mn##t=m##t>>(shift); \
    float low##t=d##t*CODE(sc##t&63),high##t=d##t*CODE((sc##t>>8)&63); \
    float mlo##t=dm##t*CODE(mn##t&63),mhi##t=dm##t*CODE((mn##t>>8)&63); \
    unsigned u##t=U16(p##t),v##t=U16(p##t+8),y##t=U16(p##t+16),zv##t=U16(p##t+24)
#define FOUR(k,half,u,v) MMA(k,PAIR(half(0,u),half(0,v)),PAIR(half(1,u),half(1,v)))
#define GROUP(k,s,m,shift) do { \
    Q4(0,w,k,s,m,shift); \
    SECOND(Q4(1,other,k,s,m,shift);) \
    FOUR(0,LO,u,v); FOUR(1,LO,y,zv); \
    FOUR(2,HI,u,v); FOUR(3,HI,y,zv); \
    x+=512; \
} while (0)
        GROUP(0,a,b,0);
        GROUP(1,a,b,16);
        GROUP(2,scale,mins,0);
        GROUP(3,scale,mins,16);
        w+=144;
        SECOND(other+=144;)
    }
#endif
    unsigned token=lane/4;
    out+=token*rows+base+i;
    if (token<n) { out[0]=cf_cuda_mma_read(0); out[1]=cf_cuda_mma_read(1); }
    if (token+8<n) { out[8*rows]=cf_cuda_mma_read(2); out[8*rows+1]=cf_cuda_mma_read(3); }
#define STORE(k,a) \
    if (token+(k)<n) { out[(k)*rows]=VALUE(a,0); out[(k)*rows+1]=VALUE(a,1); } \
    if (token+(k)+8<n) { out[((k)+8)*rows]=VALUE(a,2); out[((k)+8)*rows+1]=VALUE(a,3); }
    STORE(16,1)
#ifdef GG_LONG
    STORE(32,2)
    STORE(48,3)
#ifdef GG_CALL
    STORE(64,8)
    STORE(80,10)
#endif
    out+=8;
    STORE(0,4)
    STORE(16,5)
    STORE(32,6)
    STORE(48,7)
#ifdef GG_CALL
    STORE(64,9)
    STORE(80,11)
#endif
#endif
}
