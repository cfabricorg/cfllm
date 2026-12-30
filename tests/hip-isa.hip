// Device-only LLVM probe for the generated grid without ROCm headers.
// Supply only the HIP builtins used by this kernel. This approximates the
// runtime's shuffle lowering and does not check the HIP host launch ABI.
#define __global__ __attribute__((global))
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
struct Dim { unsigned x; };
#define threadIdx Dim{__builtin_amdgcn_workitem_id_x()}
#define blockIdx Dim{__builtin_amdgcn_workgroup_id_x()}
#define blockDim Dim{__builtin_amdgcn_workgroup_size_x()}
#define gridDim Dim{__builtin_amdgcn_grid_size_x()/blockDim.x}
#define __uint_as_float(x) __builtin_bit_cast(float,(unsigned)(x))
static __device__ float __shfl_down(float x,int delta,int width) {
    unsigned lane=threadIdx.x%width;
    unsigned src=lane+delta<(unsigned)width ? lane+delta : lane;
    return __builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(src*4,__builtin_bit_cast(int,x)));
}

#include "hip-abi.h"
#include "batch.hip.inc"

// Use the same by-value group ABI and block partition as the native code.
template<bool single>
static __device__ void grouped_grid(const HipGroup &group) {
    using Slot=unsigned long long;
    unsigned block=blockIdx.x;
    for (unsigned i=0;i<group.count;i++) {
        const auto &m=group.matrix[i];
        unsigned blocks=(m.rows+3)/4;
        if (block<blocks) {
            unsigned row=(group.input_rows>>(3*i))&7;
            Slot args[]={(Slot)(group.x+row*group.cols),(Slot)m.weights,(Slot)(group.out+m.offset),
                         m.rows,group.cols,single ? 1u : group.batch};
            cf_chapel_grid_at(args,block);
            return;
        }
        block-=blocks;
    }
}

extern "C" __global__ void decode(HipGroup group) { grouped_grid<true>(group); }
extern "C" __global__ void prefill(HipGroup group) { grouped_grid<false>(group); }

// Compile the shared packed, GGUF and TinyStories grids for the same target.
#define __shared__ __attribute__((shared))
#define __syncthreads() __builtin_amdgcn_s_barrier()
#define rsqrtf(x) __builtin_amdgcn_rsqf(x)
#define exp2f(x) __builtin_exp2f(x)
static __device__ float __shfl_xor(float x,int delta,int width) {
    unsigned src=threadIdx.x%width ^ delta;
    return __builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(src*4,__builtin_bit_cast(int,x)));
}
#include "hip-wave.h"
#include "q4-wave.h"
template __global__ void q4hip::dense<GG_Q8_0>(Q4Matrix,int,const float *,float *,int);
template __global__ void q4hip::dense<GG_BF16>(Q4Matrix,int,const float *,float *,int);
template __global__ void q4hip::dense<GG_Q3_K>(Q4Matrix,int,const float *,float *,int);
