#include "cf_cuda_route.h"

// Keep the gate and normalized weights on device for expertmix. Only
// the small index list and the active counts go to the weight binder.
void qroute(const float *scores, unsigned *ids, float *weights, unsigned *keep,
            unsigned rows, unsigned count, unsigned percent, float *gate) {
    cf_cuda_route_top8(scores,ids,weights,keep,rows,count,percent);
    unsigned row=__cf_tid()/32;
    if (row<rows && !cf_cuda_lane())
        gate[row]=1.0f/(1.0f+cf_cuda_exp2(-1.44269504f*gate[row]));
}
