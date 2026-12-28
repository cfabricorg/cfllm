#include "cf_cuda.h"
#include "attention.h"

// One full warp per (query, split, head). Consecutive groups of eight
// warps read the same KV head. Keep all eight output channels per lane
// live while merging each new score into an online softmax.
void attention(const float *queries,const float *keys,const float *values,
               const unsigned *indices,float *partial,unsigned parts,unsigned first) {
    unsigned warp=__cf_tid()/32;
    unsigned lane=cf_cuda_lane();
    unsigned head=warp%16;
    // Blocks of four warps tile the 16 heads exactly. Derive the split
    // from the block so the compiler sees a uniform softmax loop bound.
    unsigned group=cf_cuda_block()*(cf_cuda_block_size()/32)/16;
    // Locate the query within a four-row group without variable division.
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
    float q0=q[0], q1=q[32], q2=q[64], q3=q[96];
    float q4=q[128], q5=q[160], q6=q[192], q7=q[224];
    float v0=0, v1=0, v2=0, v3=0, v4=0, v5=0, v6=0, v7=0;
    float peak=-3.4e38f, mass=0;
    for (unsigned t=start; t<end; t++) {
        unsigned offset=(indices ? indices[t+1] : t)*512+(head/8)*256+lane;
        const float *k=keys+offset;
        const float *v=values+offset;
        float a=q0*k[0]+q1*k[32];
        float b=q2*k[64]+q3*k[96];
        float c=q4*k[128]+q5*k[160];
        float d=q6*k[192]+q7*k[224];
        float score=cf_cuda_warp_sum((a+b)+(c+d))*0.0625f;
        float next=peak>score ? peak : score;
        float old=cf_cuda_exp2((peak-next)*1.44269504f);
        float weight=cf_cuda_exp2((score-next)*1.44269504f);
        mass=mass*old+weight;
        peak=next;
        v0=v0*old+weight*v[0];
        v1=v1*old+weight*v[32];
        v2=v2*old+weight*v[64];
        v3=v3*old+weight*v[96];
        v4=v4*old+weight*v[128];
        v5=v5*old+weight*v[160];
        v6=v6*old+weight*v[192];
        v7=v7*old+weight*v[224];
    }
    float *out=partial+warp*ATTENTION_PARTIAL+lane;
    out[0]=v0; out[32]=v1; out[64]=v2; out[96]=v3;
    out[128]=v4; out[160]=v5; out[192]=v6; out[224]=v7;
    if (!lane) { out[256]=peak; out[257]=mass; }
}
