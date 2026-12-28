// The same row kernel runs as CFabric PTX and as native HIP wave32 code.
// A warp owns a single output. NVFP4 pairs are adjacent. MXFP4 pairs
// straddle the two halves of a 32-element block.
#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define LOCAL static inline
#define GRID
#else
#define LOCAL static __device__ inline
#define GRID __global__
#endif
#include "../linear.h"

LOCAL float fp4_value(unsigned code) {
    unsigned mag=code&7;
    float value=mag<4 ? 0.5f*mag : mag<6 ? mag-2 : 2*mag-8;
    return code&8 ? -value : value;
}

GRID void linear(const unsigned char *w,const unsigned char *scales,float factor,
                 unsigned rows,unsigned cols,const float *x,float *out,unsigned n,unsigned type) {
    unsigned lane=cf_cuda_lane(), warp=__cf_tid()/32;
    if (warp>=rows*n) return;
    unsigned row=warp%rows;
    x+=(warp/rows)*cols;
    float sum=0;
    if (type==LINEAR_BF16) {
        const unsigned short *p=(const unsigned short *)w+row*cols;
        for (unsigned j=lane;j<cols;j+=32)
            sum+=cf_cuda_from_bf16(p[j])*x[j];
    } else if (type==LINEAR_NVFP4) {
        w+=row*(cols/2);
        scales+=row*(cols/16);
        for (unsigned j=lane;j<cols/2;j+=32) {
            unsigned b=w[j], s=scales[j/8], e=s>>3;
            float scale=e ? cf_cuda_uint_as_float(((e+120)<<23)|((s&7)<<20)) : s*(1.0f/512);
            if (s>=127) scale=cf_cuda_uint_as_float(0x7fc00000u);
            sum+=scale*(fp4_value(b)*x[2*j]+fp4_value(b>>4)*x[2*j+1]);
        }
        sum*=factor;
    } else {
        w+=row*(cols/32*17);
        for (unsigned j=lane;j<cols/2;j+=32) {
            unsigned block=j/16, k=j%16, at=block*32+k;
            unsigned e=w[block*17], b=w[block*17+1+k];
            float scale=cf_cuda_uint_as_float(e ? e<<23 : 0x00400000u);
            sum+=scale*(fp4_value(b)*x[at]+fp4_value(b>>4)*x[at+16]);
        }
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) out[warp]=sum;
}
