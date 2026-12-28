#include "scratch.h"
#include "../draft.h"

// A 128-thread block owns one 128-channel query head. Each of four warps
// walks a disjoint part of its causal window with an online softmax.
void draft(const float *queries,const float *keys,const float *values,
           float *out,unsigned pos) {
    unsigned head=cf_cuda_block();
    unsigned tid=cf_cuda_thread();
    unsigned warp=tid/32, lane=cf_cuda_lane();
    unsigned end=pos+head/16+1;
    unsigned first=end>DRAFT_WINDOW ? end-DRAFT_WINDOW : 0;
    unsigned slot=(first+warp)%DRAFT_CAPACITY;
    unsigned offset=((head/8)%2)*128+lane;
    const float *q=queries+head*128+lane;
    float q0=q[0], q1=q[32], q2=q[64], q3=q[96];
    float v0=0, v1=0, v2=0, v3=0, peak=-3.4e38f, mass=0;
    for (unsigned t=first+warp; t<end; t+=4) {
        const float *k=keys+slot*256+offset;
        const float *v=values+slot*256+offset;
        float dot=(q0*k[0]+q1*k[32])+(q2*k[64]+q3*k[96]);
        float score=cf_cuda_warp_sum(dot)*0.08838834765f;
        float next=peak>score ? peak : score;
        float old=cf_cuda_exp2((peak-next)*1.44269504f);
        float weight=cf_cuda_exp2((score-next)*1.44269504f);
        v0=v0*old+v[0]*weight;
        v1=v1*old+v[32]*weight;
        v2=v2*old+v[64]*weight;
        v3=v3*old+v[96]*weight;
        mass=mass*old+weight;
        peak=next;
        slot+=4;
        if (slot>=DRAFT_CAPACITY) slot-=DRAFT_CAPACITY;
    }
    // Even empty warps publish zero mass and reach the barrier.
    float *buf=SHARED_FLOATS(4*128+4+4);
    float *row=buf+warp*128+lane;
    row[0]=v0; row[32]=v1; row[64]=v2; row[96]=v3;
    if (!lane) { buf[512+warp]=peak; buf[516+warp]=mass; }
    cf_cuda_barrier();
    float top=buf[512];
    for (unsigned i=1; i<4; i++) if (buf[512+i]>top) top=buf[512+i];
    float total=0, sum=0;
    for (unsigned i=0; i<4; i++) {
        float a=cf_cuda_exp2((buf[512+i]-top)*1.44269504f);
        total+=a*buf[516+i];
        sum+=a*buf[i*128+tid];
    }
    out[head*128+tid]=sum/total;
}
