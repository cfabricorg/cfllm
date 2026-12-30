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

static __device__ const float iq4_levels[16]={
    -127.f,-104.f,-83.f,-65.f,-49.f,-35.f,-22.f,-10.f,
    1.f,13.f,25.f,38.f,53.f,69.f,89.f,113.f
};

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
            float w=scale*iq4_levels[(pair>>(lane/16*4))&15];
            int j0=32*g+lane;
            #pragma unroll
            for (int t=0;t<tile;t++) sum[t]+=w*x[t*cols+j+j0];
        }
    }
}

template<int tile>
static __device__ inline void q8_lane(const unsigned char *p,const float *x,
                                     int cols,int lane,float *sum) {
    int b=0;
    for (;b+128<=cols;b+=128,p+=136) {
        float d0=cf_cuda_from_f16(*(const unsigned short *)(p));
        float d1=cf_cuda_from_f16(*(const unsigned short *)(p+34));
        float d2=cf_cuda_from_f16(*(const unsigned short *)(p+68));
        float d3=cf_cuda_from_f16(*(const unsigned short *)(p+102));
        float w0=d0*(float)((const signed char *)(p+2))[lane];
        float w1=d1*(float)((const signed char *)(p+36))[lane];
        float w2=d2*(float)((const signed char *)(p+70))[lane];
        float w3=d3*(float)((const signed char *)(p+104))[lane];
        #pragma unroll
        for (int t=0;t<tile;t++) {
            const float *xt=x+t*cols+b+lane;
            sum[t]+=w0*xt[0];
            sum[t]+=w1*xt[32];
            sum[t]+=w2*xt[64];
            sum[t]+=w3*xt[96];
        }
    }
    for (;b<cols;b+=32,p+=34) {
        float d=cf_cuda_from_f16(*(const unsigned short *)p);
        float w=d*(float)((const signed char *)(p+2))[lane];
        #pragma unroll
        for (int t=0;t<tile;t++) sum[t]+=w*x[t*cols+b+lane];
    }
}

template<int tile>
static __device__ inline void bf16_lane(const unsigned char *p,const float *x,
                                        int cols,int lane,float *sum) {
    const unsigned short *src=(const unsigned short *)p;
    int j=lane;
    for (;j+96<cols;j+=128) {
        float w0=cf_cuda_from_bf16(src[j]),w1=cf_cuda_from_bf16(src[j+32]);
        float w2=cf_cuda_from_bf16(src[j+64]),w3=cf_cuda_from_bf16(src[j+96]);
        #pragma unroll
        for (int t=0;t<tile;t++) {
            const float *xt=x+t*cols+j;
            sum[t]+=w0*xt[0];
            sum[t]+=w1*xt[32];
            sum[t]+=w2*xt[64];
            sum[t]+=w3*xt[96];
        }
    }
    for (;j<cols;j+=32) {
        float v=cf_cuda_from_bf16(src[j]);
        #pragma unroll
        for (int t=0;t<tile;t++) sum[t]+=v*x[t*cols+j];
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
    else if (type==GG_Q8_0) q8_lane<tile>(p,x,m.cols,lane,sum);
    else if (type==GG_BF16) bf16_lane<tile>(p,x,m.cols,lane,sum);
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

struct DenseBatch {
    int count,n,total_waves,wave_off[4],stride[4];
    const float *x;
    float *out[4];
    Q4Matrix m[4];
};

template<int type>
static __device__ inline void dense_batch_row(const DenseBatch &b,int i,int row,int n,
                                              const float *x,float *out,int t) {
    if (n-t>=4) dense_row<type,4>(b.m[i],b.stride[i],row,x,out);
    else for (;t<n;t++,x+=b.m[i].cols,out+=b.m[i].rows)
        dense_row<type,1>(b.m[i],b.stride[i],row,x,out);
}

__global__ void dense_batch(DenseBatch b) {
    int wave=__cf_tid()/32;
    if (wave>=b.total_waves) return;
    int i=0;
    while (i+1<b.count && wave>=b.wave_off[i+1]) i++;
    int local=wave-b.wave_off[i];
    int n=b.n,t=n>4 ? (local%2)*4 : 0;
    int row=n>4 ? local/2 : local;
    if (row>=b.m[i].rows) return;
    const float *x=b.x+t*b.m[i].cols;
    float *out=b.out[i]+t*b.m[i].rows;
    if (b.m[i].type==GG_Q3_K) dense_batch_row<GG_Q3_K>(b,i,row,n,x,out,t);
    else if (b.m[i].type==GG_Q8_0) dense_batch_row<GG_Q8_0>(b,i,row,n,x,out,t);
    else if (b.m[i].type==GG_BF16) dense_batch_row<GG_BF16>(b,i,row,n,x,out,t);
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
// Qwen4 DeltaNet state resident on device. Each layer owns an FP32
// DeltaState: 8192*3 convolution history followed by 32*128*128 memory.
__global__ void delta_conv(const float *packed,const unsigned short *filter,
                           float *history,float *out) {
    int i=__cf_tid();
    if (i>=8192) return;
    const unsigned short *w=filter+4*i;
    float w0=cf_cuda_from_bf16(w[0]),w1=cf_cuda_from_bf16(w[1]);
    float w2=cf_cuda_from_bf16(w[2]),w3=cf_cuda_from_bf16(w[3]);
    float *p=history+3*i;
    float a=p[0],b=p[1],c=p[2],raw=packed[i];
    float v=a*w0+b*w1+c*w2+raw*w3;
    out[i]=v/(1.f+cf_cuda_exp2(-1.44269504f*v));
    p[0]=b; p[1]=c; p[2]=raw;
}

// Each 32-lane subgroup owns four consecutive output rows of one head,
// holding four state values per lane. All 32 heads are one grid.
__global__ void delta_mem(const float *packed,float *memory,
                          const float *decay,const float *beta,float *out,int gguf) {
    int wave=__cf_tid()/32,row=wave*4,h=row/128,lane=cf_cuda_lane();
    if (row>=4096) return;
    float *sp=memory+row*128+lane;
    float a[4],b[4],c[4],d[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        a[i]=sp[i*128]; b[i]=sp[i*128+32]; c[i]=sp[i*128+64]; d[i]=sp[i*128+96];
    }
    const float *q=packed+(gguf ? h%16 : h/2)*128+lane,*k=q+2048;
    float q0=q[0],q1=q[32],q2=q[64],q3=q[96];
    float k0=k[0],k1=k[32],k2=k[64],k3=k[96];
    float qq=cf_cuda_warp_sum(q0*q0+q1*q1+q2*q2+q3*q3);
    float kk=cf_cuda_warp_sum(k0*k0+k1*k1+k2*k2+k3*k3);
    float qs=cf_cuda_rsqrt((qq+1e-6f)*128.0f);
    float ks=cf_cuda_rsqrt(kk+1e-6f);
    float r=decay[h],rate=beta[h];
    #pragma unroll
    for (int i=0;i<4;i++) {
        float pred=a[i]*k0+b[i]*k1+c[i]*k2+d[i]*k3;
        float update=(packed[4096+row+i]-r*cf_cuda_warp_sum(pred)*ks)*rate*ks;
        a[i]=a[i]*r+update*k0; b[i]=b[i]*r+update*k1;
        c[i]=c[i]*r+update*k2; d[i]=d[i]*r+update*k3;
        float sum=cf_cuda_warp_sum(a[i]*q0+b[i]*q1+c[i]*q2+d[i]*q3);
        if (!lane) out[row+i]=sum*qs;
        sp[i*128]=a[i]; sp[i*128+32]=b[i]; sp[i*128+64]=c[i]; sp[i*128+96]=d[i];
    }
}

// One warp normalizes and gates one head's 128 output channels.
__global__ void delta_gate(float *y,const float *z,const float *norm) {
    int h=__cf_tid()/32,lane=cf_cuda_lane();
    float *yp=y+h*128;
    const float *zp=z+h*128;
    float v0=yp[lane],v1=yp[lane+32],v2=yp[lane+64],v3=yp[lane+96];
    float ss=cf_cuda_warp_sum(v0*v0+v1*v1+v2*v2+v3*v3);
    float scale=cf_cuda_rsqrt(ss/128.0f+1e-6f);
    const int off[4]={0,32,64,96};
    const float v[4]={v0,v1,v2,v3};
    #pragma unroll
    for (int i=0;i<4;i++) {
        int j=lane+off[i];
        yp[j]=v[i]*scale*norm[j]/(1.f+cf_cuda_exp2(-1.44269504f*zp[j]));
    }
}

// Hyper-connection mixing: first prepare 256 activated rows and extract
// the four injection scales, then mix the four residual streams.
__global__ void hc_prepare(const float *low,float *activated,float *inject,int n) {
    int id=__cf_tid();
    if (id>=n*256) return;
    int t=id/256,j=id%256;
    float z=low[t*260+j]*0.25f;
    activated[t*256+j]=z/(1.f+cf_cuda_exp2(-1.44269504f*z));
    if (j<4) inject[t*4+j]=low[t*260+256+j];
}

__global__ void hc_apply(const float *x,const float *gates,float *out,int n) {
    int id=__cf_tid();
    if (id>=n*2048) return;
    int t=id/2048,j=id%2048,base=t*8192+j;
    float sum=0.f;
    #pragma unroll
    for (int h=0;h<4;h++) {
        int k=base+h*2048;
        sum+=x[k]/(1.f+cf_cuda_exp2(-1.44269504f*gates[k]));
    }
    out[t*2048+j]=sum*0.25f;
}

__global__ void delta_rates(const float *a,const float *b,const float *dt,
                            const double *slope,float *alpha,float *beta,int n) {
    int i=__cf_tid();
    if (i>=n*32) return;
    int h=i%32;
    double u=(double)a[i]+(double)dt[h];
    double step=u>20.0 ? u : log1p(exp(u));
    alpha[i]=(float)exp(slope[h]*step);
    beta[i]=(float)(1.0/(1.0+exp(-(double)b[i])));
}

__global__ void moe_combine(float *out,const float *y,const float *gate,int n) {
    int id=__cf_tid();
    if (id>=n*2048) return;
    out[id]+=gate[id/2048]*y[id];
}

}
