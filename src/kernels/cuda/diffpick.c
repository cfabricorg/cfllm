#include "scratch.h"

// Exactly eight warps per vocabulary row. Exclude template controls
// and padded rows. Only the two stop IDs can terminate a completion.
void diffpick(const float *scores,float *output,unsigned stop) {
    unsigned t=cf_cuda_thread(),lane=t%32,row=cf_cuda_block();
    float *shared=SHARED_FLOATS(16);
    scores+=row*151936;
    float high=-3.4e38f;
    unsigned id=0;
    // 592 full stripes, then a short stripe containing the stop IDs.
    // Issue independent reads together. Keep increasing ID order for
    // both argmax ties and the per-lane FP32 probability denominator.
#define STRIPES(op) do { \
    op(0) op(1) op(2) op(3) op(4) op(5) op(6) op(7) \
    op(8) op(9) op(10) op(11) op(12) op(13) op(14) op(15) \
} while(0)
#define PEAK(j) { \
    float x=scores[i+256*(j)]; \
    if (!(x>=-1e20f && x<=1e20f)) x=1e30f; \
    if (x>high) { high=x; id=i+256*(j); } \
}
    for (unsigned i=t;i<151552;i+=4096) STRIPES(PEAK);
    unsigned i=151552+t;
    int tail=i<151643 || (stop && (i==151643 || i==151645));
    if (tail) PEAK(0)
    float p=cf_cuda_warp_max(high);
    float idx=cf_cuda_warp_max(p==high ? -(float)id : -1e30f);
    if (!lane) { shared[t/32]=p; shared[t/32+8]=idx; }
    cf_cuda_barrier();
    float peak=cf_cuda_warp_max(shared[lane%8]);
    float win=cf_cuda_warp_max(peak==shared[lane%8] ? shared[lane%8+8] : -1e30f);
    cf_cuda_barrier();
    float mass=0;
#define MASS(j) mass+=cf_cuda_exp2((scores[i+256*(j)]-peak)*1.44269504f);
    for (unsigned i=t;i<151552;i+=4096) STRIPES(MASS);
    if (tail) MASS(0)
    mass=cf_cuda_warp_sum(mass);
    if (!lane) shared[t/32]=mass;
    cf_cuda_barrier();
    mass=cf_cuda_warp_sum(lane<8 ? shared[lane] : 0);
    if (!t) {
        output[2*row]=-win;
        output[2*row+1]=peak<=1e20f ? 1/mass : -1;
    }
}
