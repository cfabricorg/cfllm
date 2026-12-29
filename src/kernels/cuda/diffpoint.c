#include "cf_cuda.h"
#include "ggvalue.h"

// One launch for embedding, residual addition, compacting masked rows,
// or Q/K head normalization and split-half rotation. All rows are full.
void diffpoint(float *out,const float *src,const int *index,unsigned type,unsigned op,
               const float *angles,unsigned heads) {
    unsigned i=__cf_tid();
    if (op==0) {
        const unsigned char *w=(const unsigned char *)src;
        out[i]=gg_value(w+index[i/1024]*gg_row_bytes(type,1024),type,i%1024);
    } else if (op==1) out[i]+=src[i];
    else if (op==2) out[i]=src[index[i/1024]*1024+i%1024];
    else {
        unsigned lane=cf_cuda_lane(),row=i/32;
        float *x=out+row*128+lane;
        float a=x[0],b=x[32],c=x[64],d=x[96];
        float f=cf_cuda_rsqrt(cf_cuda_warp_sum((a*a+b*b)+(c*c+d*d))/128+1e-6f);
        const unsigned short *w=(const unsigned short *)src+lane;
        if (type==GG_BF16) {
            a=a*f*cf_cuda_from_bf16(w[0]); b=b*f*cf_cuda_from_bf16(w[32]);
            c=c*f*cf_cuda_from_bf16(w[64]); d=d*f*cf_cuda_from_bf16(w[96]);
        } else {
            src+=lane;
            a=a*f*src[0]; b=b*f*src[32]; c=c*f*src[64]; d=d*f*src[96];
        }
        angles+=row/heads*128+lane;
        x[0]=a*angles[0]-c*angles[64]; x[64]=c*angles[0]+a*angles[64];
        x[32]=b*angles[32]-d*angles[96]; x[96]=d*angles[32]+b*angles[96];
    }
}
