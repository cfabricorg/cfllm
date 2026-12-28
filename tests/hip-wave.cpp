// Execute the actual emitted grid on hosts without ROCm. Visit lanes high
// to low so the source lane for each shuffle has recorded its input.
#include "../src/kernels/hip.h"
#include <cassert>
#include <cstring>
struct Dim { int x; };
static Dim blockIdx, threadIdx, gridDim, blockDim;
static int call;
static float partial[8*5][32];
static float __shfl_down(float value,int delta,int width) {
    int lane=threadIdx.x%32;
    assert(width==32 && call<8*5);
    float *inputs=partial[call++];
    inputs[lane]=value;
    return lane+delta<32 ? inputs[lane+delta] : value;
}
static float __uint_as_float(unsigned bits) {
    float x;
    memcpy(&x,&bits,4);
    return x;
}
#define __global__
#define __device__
#include "batch.hip.inc"

static int run(int n,const float *x,const CudaOutput *ops,int count) {
    using Slot=unsigned long long;
    for (int i=0;i<count;i++) {
        const auto &op=ops[i];
        Slot args[]={(Slot)x,(Slot)op.weights,(Slot)op.out,(Slot)op.rows,(Slot)op.cols,(Slot)n};
        blockDim.x=128;
        gridDim.x=(op.rows+3)/4;
        for (blockIdx.x=0;blockIdx.x<gridDim.x;blockIdx.x++)
            for (threadIdx.x=127;threadIdx.x>=0;threadIdx.x--) {
                call=0;
                cf_k_0(args,nullptr);
                int row=blockIdx.x*4+threadIdx.x/32;
                assert(call==(row<op.rows ? n*5 : 0));
            }
    }
    return 0;
}
extern "C" HipProject cfllm_hip_init() { return run; }
