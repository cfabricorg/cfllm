#include "cf_cuda.h"

// One thread owns a channel across the entire tile. Successive tiles
// execute in stream order, so no atomics or per-token transfers are needed.
void g4energy(const float *act,float *energy,unsigned width,unsigned n) {
    unsigned i=__cf_tid();
    float sum=energy[i];
    for (unsigned r=0;r<n;r++) {
        float v=act[r*width+i];
        sum+=v*v;
    }
    energy[i]=sum;
}
