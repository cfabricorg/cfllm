#include "cf_cuda.h"
#include "attention.h"

// A warp reads one KV row for four consecutive query heads. For each
// head, preserve the dot-product tree and merge scores in time order.
// Each lane owns channels lane + 32*i for i in [0,8).
#define LOAD(H,I) float q##H##I=q[(H)*512+(I)*32], v##H##I=0
#define EACH(H,OP) OP(H,0); OP(H,1); OP(H,2); OP(H,3); OP(H,4); OP(H,5); OP(H,6); OP(H,7)
#define UPDATE(H,I) v##H##I=v##H##I*old##H+weight##H*v[(I)*32]
#define STORE(H,I) out[(H)*ATTENTION_PARTIAL+(I)*32]=v##H##I
#define SCORE(H) \
    float a##H=q##H##0*k[0]+q##H##1*k[32]; \
    float b##H=q##H##2*k[64]+q##H##3*k[96]; \
    float c##H=q##H##4*k[128]+q##H##5*k[160]; \
    float d##H=q##H##6*k[192]+q##H##7*k[224]; \
    float score##H=cf_cuda_warp_sum((a##H+b##H)+(c##H+d##H))*0.0625f
#define WEIGHTS(H) \
    float next##H=peak##H>score##H ? peak##H : score##H; \
    float old##H=cf_cuda_exp2((peak##H-next##H)*1.44269504f); \
    float weight##H=cf_cuda_exp2((score##H-next##H)*1.44269504f); \
    mass##H=mass##H*old##H+weight##H; \
    peak##H=next##H

void attention(const float *queries,const float *keys,const float *values,
               const unsigned *indices,float *partial,unsigned parts,unsigned first) {
    unsigned warp=__cf_tid()/32;
    unsigned lane=cf_cuda_lane();
    unsigned head=warp%4*4;
    // Four warps cover all 16 heads. Each block has a common loop bound.
    unsigned group=cf_cuda_block();
    unsigned base=group>=4*parts ? 4 : 0;
    group-=base*parts;
    unsigned local=(group>=parts)+(group>=2*parts)+(group>=3*parts);
    unsigned row=base+local;
    unsigned start=(group-local*parts)*ATTENTION_SPLIT;
    unsigned end=first+row;
    if (indices) {
        indices+=row*ATTENTION_STRIDE;
        end=indices[0];
    }
    if (start>=end) return;
    if (end>start+ATTENTION_SPLIT) end=start+ATTENTION_SPLIT;
    const float *q=queries+(row*16+head)*512+lane;
    EACH(0,LOAD); EACH(1,LOAD); EACH(2,LOAD); EACH(3,LOAD);
    float peak0=-3.4e38f, mass0=0, peak1=-3.4e38f, mass1=0;
    float peak2=-3.4e38f, mass2=0, peak3=-3.4e38f, mass3=0;
    for (unsigned t=start; t<end; t++) {
        unsigned offset=(indices ? indices[t+1] : t)*512+(head/8)*256+lane;
        const float *k=keys+offset;
        const float *v=values+offset;
        SCORE(0); SCORE(1); SCORE(2); SCORE(3);
        WEIGHTS(0); WEIGHTS(1); WEIGHTS(2); WEIGHTS(3);
        EACH(0,UPDATE); EACH(1,UPDATE); EACH(2,UPDATE); EACH(3,UPDATE);
    }
    float *out=partial+warp*4*ATTENTION_PARTIAL+lane;
    EACH(0,STORE); EACH(1,STORE); EACH(2,STORE); EACH(3,STORE);
    if (!lane) {
        out[256]=peak0; out[257]=mass0;
        out[ATTENTION_PARTIAL+256]=peak1; out[ATTENTION_PARTIAL+257]=mass1;
        out[2*ATTENTION_PARTIAL+256]=peak2; out[2*ATTENTION_PARTIAL+257]=mass2;
        out[3*ATTENTION_PARTIAL+256]=peak3; out[3*ATTENTION_PARTIAL+257]=mass3;
    }
}
