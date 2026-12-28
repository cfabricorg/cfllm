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
#include "../src/kernels/hip-group.h"
#include <vector>

static int run(int n,const float *x,const CudaOutput *ops,int count) {
    HipGroup group{};
    for (int i=0;i<count;i++) group.append(ops[i].weights,ops[i].rows,n);
    std::vector<float> out(group.elements);
    blockDim.x=128;
    gridDim.x=group.blocks;
    for (blockIdx.x=0;blockIdx.x<gridDim.x;blockIdx.x++)
        for (threadIdx.x=127;threadIdx.x>=0;threadIdx.x--) {
            call=0;
            if (n==1) grouped_grid<true>(group,x,out.data(),ops[0].cols,n);
            else grouped_grid<false>(group,x,out.data(),ops[0].cols,n);
            assert(call==0 || call==n*5);
        }
    for (int i=0;i<count;i++)
        memcpy(ops[i].out,out.data()+group.matrices[i].offset,n*ops[i].rows*sizeof(float));
    return 0;
}
extern "C" HipProject cfllm_hip_init() { return run; }
