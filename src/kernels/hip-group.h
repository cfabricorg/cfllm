#ifndef CFLLM_HIP_GROUP_H
#define CFLLM_HIP_GROUP_H
#include "batch.hip.inc"

// Every block belongs to exactly one matrix. The four waves in its last
// block may cover fewer than four rows. Output offsets exclude padding.
struct HipGroup {
    struct Matrix {
        const void *weights;
        int rows, first, offset;
    } matrices[CUDA_PROJECTIONS];
    int count, blocks, elements;

    void append(const void *weights,int rows,int n) {
        matrices[count++]={weights,rows,blocks,elements};
        blocks+=(rows+3)/4;
        elements+=n*rows;
    }
};

template<bool single>
static __device__ inline void grouped_grid(const HipGroup &group,const float *x,float *out,int cols,int n) {
    using Slot=unsigned long long;
    int i=group.count-1;
    while (i && blockIdx.x<(unsigned)group.matrices[i].first) --i;
    const auto &m=group.matrices[i];
    Slot args[]={(Slot)x,(Slot)m.weights,(Slot)(out+m.offset),(Slot)m.rows,
                 (Slot)cols,single ? 1ULL : (Slot)n};
    cf_chapel_grid_at(args,blockIdx.x-m.first);
}
#endif
