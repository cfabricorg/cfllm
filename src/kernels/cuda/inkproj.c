#include "cf_cuda.h"

// One warp per output row. Each four-word descriptor gives the exclusive
// row end, device weights, input offset in floats and packed block stride
// in ushorts (zero for BF16). All matrices share a contiguous output.
void inkproj(const unsigned long *group,const float *inputs,float *out,unsigned rows,unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned idx=__cf_tid()/32;
    if (idx>=rows) return;
    unsigned start=0;
    while (idx>=group[0]) {
        start=group[0];
        group+=4;
    }
    unsigned row=idx-start;
    const unsigned short *w=(const unsigned short *)group[1];
    const float *x=inputs+group[2];
    unsigned stride=group[3];
    float a=0,b=0,c=0,d=0;
    if (stride) {
        // Keep the 16-entry codebook in the warp. Each lane consumes four
        // nibbles at columns lane + 32*j and the corresponding BF16 scales.
        float entry=((const float *)w)[lane];
        w+=64+row*(cols/128)*stride;
        for (unsigned i=0;i<cols;i+=128) {
            unsigned codes=w[lane];
            const unsigned short *s=w+32;
            float s0=cf_cuda_from_bf16(s[stride==34 ? 0 : lane/16]);
            float s1=stride==34 ? s0 : cf_cuda_from_bf16(s[2+lane/16]);
            float s2=cf_cuda_from_bf16(s[stride==34 ? 1 : 4+lane/16]);
            float s3=stride==34 ? s2 : cf_cuda_from_bf16(s[6+lane/16]);
            const float *p=x+i+lane;
            a+=p[0]*s0*cf_cuda_shuffle_index(entry,codes&15);
            b+=p[32]*s1*cf_cuda_shuffle_index(entry,(codes>>4)&15);
            c+=p[64]*s2*cf_cuda_shuffle_index(entry,(codes>>8)&15);
            d+=p[96]*s3*cf_cuda_shuffle_index(entry,(codes>>12)&15);
            w+=stride;
        }
    } else {
        const unsigned *pairs=(const unsigned *)(w+row*cols);
        for (unsigned j=lane;j<cols/2;j+=64) {
            unsigned lo=pairs[j],hi=pairs[j+32];
            const float *p=x+2*j;
            a+=p[0]*cf_cuda_from_bf16(lo&65535);
            b+=p[1]*cf_cuda_from_bf16(lo>>16);
            c+=p[64]*cf_cuda_from_bf16(hi&65535);
            d+=p[65]*cf_cuda_from_bf16(hi>>16);
        }
    }
    float sum=cf_cuda_warp_sum((a+b)+(c+d));
    if (!lane) out[idx]=sum;
}
