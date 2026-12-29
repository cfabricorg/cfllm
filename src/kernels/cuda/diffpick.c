#include "scratch.h"

// Exactly eight warps per vocabulary row. Exclude template controls
// and padded rows. Only the two stop IDs can terminate a completion.
void diffpick(const float *scores,float *output,unsigned stop) {
    unsigned t=cf_cuda_thread(),lane=t%32,row=cf_cuda_block();
    float *shared=SHARED_FLOATS(16);
    scores+=row*151936;
    float high=-3.4e38f;
    unsigned id=0;
    for (unsigned i=t;i<151646;i+=256) {
        if (i>=151643 && (!stop || i==151644)) continue;
        float x=scores[i];
        if (!(x>=-1e20f && x<=1e20f)) x=1e30f;
        if (x>high) { high=x; id=i; }
    }
    float p=cf_cuda_warp_max(high);
    float idx=cf_cuda_warp_max(p==high ? -(float)id : -1e30f);
    if (!lane) { shared[t/32]=p; shared[t/32+8]=idx; }
    cf_cuda_barrier();
    float peak=cf_cuda_warp_max(shared[lane%8]);
    float win=cf_cuda_warp_max(peak==shared[lane%8] ? shared[lane%8+8] : -1e30f);
    cf_cuda_barrier();
    float mass=0;
    for (unsigned i=t;i<151646;i+=256)
        if (i<151643 || (stop && i!=151644)) mass+=cf_cuda_exp2((scores[i]-peak)*1.44269504f);
    mass=cf_cuda_warp_sum(mass);
    if (!lane) shared[t/32]=mass;
    cf_cuda_barrier();
    mass=cf_cuda_warp_sum(lane<8 ? shared[lane] : 0);
    if (!t) {
        output[2*row]=-win;
        output[2*row+1]=peak<=1e20f ? 1/mass : -1;
    }
}
