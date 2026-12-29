#include "scratch.h"

// Sixteen K tiles cover the 256-wide projection. Issue independent
// loads ahead of the ordered warp accumulations.
#define STRIPE(K) do { \
    const unsigned *w=a+(K)*8; \
    unsigned long long a01=w[0]|((unsigned long long)w[32]<<32); \
    unsigned long long a23=w[64]|((unsigned long long)w[96]<<32); \
    unsigned long long l=cf_cuda_load_f32x2(b+(K)), h=cf_cuda_load_f32x2(b+(K)+8); \
    unsigned lo=cf_cuda_pack_bf16(cf_cuda_uint_as_float(l),cf_cuda_uint_as_float(l>>32)); \
    unsigned hi=cf_cuda_pack_bf16(cf_cuda_uint_as_float(h),cf_cuda_uint_as_float(h>>32)); \
    cf_cuda_mma_accum_bf16(a01,a23,lo|((unsigned long long)hi<<32)); \
} while (0)
#define FOUR(K) do { STRIPE(K); STRIPE(K+16); STRIPE(K+32); STRIPE(K+48); } while (0)

// A block projects 16 consecutive channels of all four mixer heads.
// Each warp owns one head and produces a 16 by 8 gate tile. Use the
// existing packed weight planes and the same MMA order as tiled.chpl.
void hctiled(const float *low,const unsigned *packed,const float *x,float *out,unsigned n) {
    unsigned lane=cf_cuda_lane(), thread=cf_cuda_thread();
    unsigned head=thread/32, tile=cf_cuda_block();
    unsigned g=lane/4, pair=lane%4;
    const unsigned *a=packed+(head*128+tile)*2048+lane;
    const float *b=low+(g<n ? g : 0)*256+2*pair;
    cf_cuda_mma_zero();
    FOUR(0); FOUR(64); FOUR(128); FOUR(192);

    // Eight floats of padding between token pairs keep the four
    // groups of eight lanes on distinct shared-memory banks.
    float *gates=SHARED_FLOATS(4*160);
    unsigned base=head*160+pair*40+g;
    gates[base]=cf_cuda_mma_read(0);
    gates[base+16]=cf_cuda_mma_read(1);
    gates[base+8]=cf_cuda_mma_read(2);
    gates[base+24]=cf_cuda_mma_read(3);
    cf_cuda_barrier();

    // Consume gates in the same order as hcmix, including partial tiles.
    unsigned token=thread/16, channel=tile*16+thread%16;
    if (token>=n) return;
    unsigned index=thread+8*(thread/32);
    float sum=0;
    for (unsigned j=0; j<4; j++)
        sum+=x[token*8192+channel+j*2048]/(1.0f+cf_cuda_exp2(-1.44269504f*gates[j*160+index]));
    out[token*2048+channel]=sum*0.25f;
}
