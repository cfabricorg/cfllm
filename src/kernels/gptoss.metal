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

// One SIMD group per token for RMSNorm.
kernel void rms(device const float *x [[buffer(0)]],device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],uint lane [[thread_position_in_grid]]) {
    float s=0;
    for (uint i=lane;i<2880;i+=32) s+=x[i]*x[i];
    float scale=rsqrt(simd_sum(s)/2880+1e-5f);
    for (uint i=lane;i<2880;i+=32) y[i]=x[i]*scale*w[i];
}

kernel void route(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],device uint *ids [[buffer(3)]],
    device float *scores [[buffer(4)]],uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float logits[32];
    uint lane=tid%32;
    for (uint e=tid/32;e<32;e+=8) {
        float s=0;
        for (uint i=lane;i<2880;i+=32) s+=x[i]*w[e*2880+i];
        s=simd_sum(s);
        if (!lane) logits[e]=s+bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        float s=logits[lane], best=0, sum=0;
        float p[4];
        for (uint k=0;k<4;k++) {
            float top=simd_max(s);
            uint id=simd_min(s==top ? lane : 32u);
            if (!lane) ids[k]=id;
            if (lane==id) s=-INFINITY;
            if (!k) best=top;
            p[k]=exp(top-best);
            sum+=p[k];
        }
        if (!lane) for (uint k=0;k<4;k++) scores[k]=p[k]/sum;
    }
}

inline float bf(ushort a) { return as_type<float>(uint(a)<<16); }

kernel void linear(device const ushort4 *w [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]], device const float *bias [[buffer(3)]],
    device const float *residual [[buffer(4)]], constant uint &cols [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32, lane=tid%32;
    float s=0;
    for (uint i=lane;i<cols/4;i+=32) {
        ushort4 a=w[row*(cols/4)+i];
        s+=dot(as_type<float4>(uint4(a)<<16),x[i]);
    }
    s=simd_sum(s);
    if (!lane) y[row]=s+bias[row]+residual[row];
}

// 64 query heads share eight KV heads. Cache rotated keys and plain values.
kernel void rope(device float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],device float *keys [[buffer(3)]],
    device float *values [[buffer(4)]],constant uint2 &position [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    uint head=tid/32, j=tid%32;
    uint a=(head%64)*64+j, b=a+32;
    float x=head<64 ? q[a] : k[a], y=head<64 ? q[b] : k[b];
    float ramp=clamp((float(j)-8)/10,0.f,1.f);
    float theta=position.x*pow(150000.f,-float(j)/32)*mix(1.f,1.f/32,ramp);
    float c=cos(theta)*1.34657359f, s=sin(theta)*1.34657359f;
    if (head<64) { q[a]=c*x-s*y; q[b]=s*x+c*y; }
    else {
        keys[position.y*512+a]=c*x-s*y;
        keys[position.y*512+b]=s*x+c*y;
        values[position.y*512+a]=v[a];
        values[position.y*512+b]=v[b];
    }
}

kernel void attention(device const float *q [[buffer(0)]], device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]],device const float *sinks [[buffer(3)]],
    device float *out [[buffer(4)]],constant uint &count [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    uint chunk=tid/2048, h=tid/32%64, lane=tid%32, i=h*64+lane;
    float2 query=float2(q[i],q[i+32]), result=0;
    // Include the attention sink exactly once across all partitions.
    float peak=chunk ? -INFINITY : sinks[h], sum=chunk ? 0 : 1;
    for (uint p=chunk*128;p<min(count,(chunk+1)*128);p++) {
        uint off=p*512+(h/8)*64+lane;
        float s=simd_sum(dot(query,float2(keys[off],keys[off+32])))*.125f;
        float top=max(peak,s), old=exp(peak-top), next=exp(s-top);
        sum=sum*old+next;
        result=result*old+next*float2(values[off],values[off+32]);
        peak=top;
    }
    if (count<=128) {
        out[i]=result.x/sum;
        out[i+32]=result.y/sum;
    } else {
        uint base=(chunk*64+h)*66;
        out[base+lane]=result.x;
        out[base+lane+32]=result.y;
        if (!lane) { out[base+64]=peak; out[base+65]=sum; }
    }
}

kernel void merge_attention(device const float *parts [[buffer(0)]],device float *out [[buffer(1)]],
    constant uint &chunks [[buffer(2)]],uint tid [[thread_position_in_grid]]) {
    uint h=tid/32,lane=tid%32;
    float peak=-INFINITY, sum=0;
    float2 result=0;
    for (uint c=0;c<chunks;c++) {
        uint base=(c*64+h)*66;
        float s=parts[base+64],top=max(peak,s),old=exp(peak-top),next=exp(s-top);
        sum=sum*old+next*parts[base+65];
        result=result*old+next*float2(parts[base+lane],parts[base+lane+32]);
        peak=top;
    }
    out[h*64+lane]=result.x/sum;
    out[h*64+lane+32]=result.y/sum;
}
