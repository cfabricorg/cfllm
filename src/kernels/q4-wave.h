// Qwen4 GGUF on Radeon. Each 32-lane subgroup owns one output row.
// Keep the two low-bit planes and the sign mask in registers for all
// eight values of a lane. Adjacent lanes read adjacent activations.
#include "q4-backend.h"
namespace q4hip {
struct Routes {
    int ids[64],widths[8];
    float weights[64];
};

template<int tile>
static __device__ inline void q3_lane(const unsigned char *p,const float *x,
                                     int cols,int lane,float *sum) {
    for (int j=0;j<cols;j+=256,p+=110) {
        float d=cf_cuda_from_f16(*(const unsigned short *)(p+108));
        #pragma unroll
        for (int g=0;g<8;g++) {
            int j0=32*g+lane;
            float w=d*(gg_q3_scale(p,j0/16)*gg_q3_value(p,j0));
            #pragma unroll
            for (int t=0;t<tile;t++) sum[t]+=w*x[t*cols+j+32*g+lane];
        }
    }
}

template<int tile>
static __device__ inline void xs_lane(const unsigned char *p,const float *x,
                                     int cols,int lane,float *sum) {
    for (int j=0;j<cols;j+=256,p+=136) {
        float d=cf_cuda_from_f16(*(const unsigned short *)p);
        #pragma unroll
        for (int g=0;g<8;g++) {
            unsigned lo=(p[4+g/2]>>(4*(g%2)))&15;
            unsigned hi=(p[2+g/4]>>(2*(g%4)))&3;
            float scale=d*(int)(lo+16*hi-32);
            unsigned pair=p[8+16*g+lane%16];
            float w=scale*iq4_level((pair>>(lane/16*4))&15);
            int j0=32*g+lane;
            #pragma unroll
            for (int t=0;t<tile;t++) sum[t]+=w*x[t*cols+j+j0];
        }
    }
}

template<int type,int tile>
static __device__ inline void bank_lane(const unsigned char *p,const float *x,
                                        int cols,int lane,float *sum) {
    if (type==GG_Q3_K) q3_lane<tile>(p,x,cols,lane,sum);
    else xs_lane<tile>(p,x,cols,lane,sum);
}

template<int type,int tile>
static __device__ inline void dense_row(Q4Matrix m,int stride,int row,const float *x,float *out) {
    int lane=cf_cuda_lane();
    const unsigned char *p=m.data+row*stride;
    float sum[tile]={};
    if (type==GG_Q3_K) q3_lane<tile>(p,x,m.cols,lane,sum);
    else for (int j=lane;j<m.cols;j+=32) {
        float w=gg_value(p,type,j);
        #pragma unroll
        for (int t=0;t<tile;t++) sum[t]+=w*x[t*m.cols+j];
    }
    for (int t=0;t<tile;t++) {
        float v=cf_cuda_warp_sum(sum[t]);
        if (!lane) out[t*m.rows+row]=v;
    }
}

template<int type>
__global__ void dense(Q4Matrix m,int stride,const float *x,float *out,int n) {
    int wave=__cf_tid()/32;
    int row=n>4 ? wave/2 : wave,t=n>4 ? (wave%2)*4 : 0;
    if (row>=m.rows) return;
    x+=t*m.cols;
    out+=t*m.rows;
    if (n-t>=4) dense_row<type,4>(m,stride,row,x,out);
    else for (;t<n;t++,x+=m.cols,out+=m.rows) dense_row<type,1>(m,stride,row,x,out);
}

// Keep the selected expert intermediates on device. The host supplies
// only active route IDs and masses, padded to eight slots per token.
template<int type>
__global__ void gate_up(const unsigned char *gate,const unsigned char *up,
                        const float *x,float *hidden,Routes routes) {
    int wave=__cf_tid()/32,slot=wave/512,t=slot/8;
    if (slot%8>=routes.widths[t]) return;
    int row=routes.ids[slot]*512+wave%512,lane=cf_cuda_lane();
    const int stride=type==GG_Q3_K ? 880 : 1088;
    float g=0,u=0;
    bank_lane<type,1>(gate+row*stride,x+t*2048,2048,lane,&g);
    bank_lane<type,1>(up+row*stride,x+t*2048,2048,lane,&u);
    g=cf_cuda_warp_sum(g);
    u=cf_cuda_warp_sum(u);
    if (!lane) hidden[wave]=g*u/(1.f+cf_cuda_exp2(-1.44269504f*g));
}

template<int type>
__global__ void down(const unsigned char *bank,const float *hidden,float *out,Routes routes) {
    int wave=__cf_tid()/32,t=wave/2048,lane=cf_cuda_lane();
    const int stride=type==GG_Q3_K ? 220 : 272;
    float sum=0;
    for (int k=0;k<routes.widths[t];k++) {
        int slot=t*8+k,row=routes.ids[slot]*2048+wave%2048;
        float v=0;
        bank_lane<type,1>(bank+row*stride,hidden+slot*512,512,lane,&v);
        sum+=routes.weights[slot]*v;
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) out[wave]=sum;
}
}
