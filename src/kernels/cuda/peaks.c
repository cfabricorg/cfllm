#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define PEAK_GRID
#else
#define PEAK_GRID __global__
#endif
#include "peaks.h"

#ifdef LINEAR_BATCH
#define BATCH_ARG ,unsigned n
#else
#define BATCH_ARG
#endif

// Each warp owns one consecutive vocabulary slice. All 32 lanes vote,
// including unused lanes in the final slice. Reject invalid scores even
// if they would never be selected. Ties go to the smallest token ID.
PEAK_GRID void peaks(const float *scores,float *out,unsigned vocab BATCH_ARG) {
    unsigned warp=__cf_tid()/32;
#ifdef LINEAR_BATCH
    unsigned parts=(vocab+HEAD_SLICE-1)/HEAD_SLICE;
    unsigned ids=n*parts;
    if (warp>=ids) return;
    unsigned row=warp/parts, part=warp%parts;
#else
    unsigned ids=HEAD_ROWS*HEAD_PARTS;
    unsigned row=warp/HEAD_PARTS, part=warp%HEAD_PARTS;
#endif
    unsigned lane=cf_cuda_lane();
    unsigned begin=part*HEAD_SLICE;
    if (begin>=vocab) return;
    unsigned end=begin+HEAD_SLICE;
    if (end>vocab) end=vocab;
    float high=-1e30f;
    unsigned id=begin;
    scores+=row*vocab;
    for (unsigned i=begin+lane; i<end; i+=32) {
        float v=scores[i];
        if (!(v>-1e20f && v<1e20f)) v=1e30f;
        if (v>high) {
            high=v;
            id=i;
        }
    }
    float peak=cf_cuda_warp_max(high);
    float winner=cf_cuda_warp_max(high==peak ? -(float)id : -1e30f);
    if (!lane) {
        out[warp]=peak;
        out[ids+warp]=-winner;
    }
}
#undef BATCH_ARG
#undef PEAK_GRID
