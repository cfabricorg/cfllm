#include <metal_stdlib>
using namespace metal;

constant float fp4[16]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};

// Each SIMD group computes one row, with 90 packed blocks shared across 32 lanes.
inline float project(device const uchar *w, device const float *x, uint lane) {
    device const float4 *input=(device const float4 *)x;
    float sum=0;
    for (uint b=lane/4;b<90;b+=8) {
        device const uchar *p=w+17*b;
        uint j=lane%4;
        uchar4 v=*(device const packed_uchar4 *)(p+1+4*j);
        float4 lo,hi;
        for (uint t=0;t<4;t++) {
            lo[t]=fp4[v[t]&15];
            hi[t]=fp4[v[t]>>4];
        }
        float partial=dot(lo,input[b*8+j])+dot(hi,input[b*8+j+4]);
        sum+=partial*as_type<float>(uint(p[0])<<23);
    }
    return simd_sum(sum);
}

kernel void gate_up(device const uchar *gate [[buffer(0)]], device const uchar *up [[buffer(1)]],
    device const float *gb [[buffer(2)]], device const float *ub [[buffer(3)]],
    device const float *x [[buffer(4)]], device const uint *ids [[buffer(5)]],
    device float *hidden [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint i=tid/32, lane=tid%32, r=ids[i/2880]*2880+i%2880;
    float g=project(gate+r*1530,x,lane);
    float u=project(up+r*1530,x,lane);
    if (!lane) {
        g=min(7.f,g+gb[r]);
        u=clamp(u+ub[r],-7.f,7.f);
        hidden[i]=(u+1)*g/(1+exp(-1.702f*g));
    }
}

kernel void down_mix(device const uchar *down [[buffer(0)]], device const float *bias [[buffer(1)]],
    device const float *hidden [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device const float *scores [[buffer(4)]], device const float *x [[buffer(5)]],
    device float *out [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint i=tid/32, lane=tid%32;
    float sum=x[i];
    for (uint k=0;k<4;k++) {
        uint r=ids[k]*2880+i;
        float d=project(down+r*1530,hidden+k*2880,lane);
        sum+=scores[k]*(d+bias[r]);
    }
    if (!lane) out[i]=sum;
}
