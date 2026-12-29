#include <metal_stdlib>
using namespace metal;

// Q, K and (local layers only) V occupy consecutive token matrices.
// Global layers normalize the same unrotated K twice with different gains.
kernel void g4_prepare(device float *qkv [[buffer(0)]],device float *cache [[buffer(1)]],
    device const float *qn [[buffer(2)]],device const float *kn [[buffer(3)]],
    device const float *angle [[buffer(4)]],constant uint4 &cfg [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    uint width=cfg.x, stride=cfg.y, n=cfg.z, heads=stride/width;
    uint lane=tid%32, group=tid/32, row=group/(32+2*heads), head=group%(32+2*heads);
    if (row>=n) return;
    bool query=head<32, value=head>=32+heads;
    uint off=row*stride+(head%heads)*width;
    uint src=query ? (row*32+head)*width : n*32*width+off+(value && width==256 ? n*stride : 0);
    uint dst=query ? src : (cfg.w+row)*2*stride+(head%heads)*width+(value ? stride : 0);
    device float *out=query ? qkv : cache;
    float ss=0;
    for (uint j=lane;j<width;j+=32) {
        float a=qkv[src+j];
        ss+=a*a;
    }
    float inv=rsqrt(simd_sum(ss)/float(width)+1e-6f);
    if (value) {
        for (uint j=lane;j<width;j+=32) out[dst+j]=qkv[src+j]*inv;
        return;
    }
    device const float *gain=query ? qn : kn;
    for (uint j=lane;j<width/2;j+=32) {
        uint k=j+width/2;
        float a=qkv[src+j]*inv*gain[j],b=qkv[src+k]*inv*gain[k];
        float c=angle[row*width+j],s=angle[row*width+k];
        out[dst+j]=a*c-b*s;
        out[dst+k]=b*c+a*s;
    }
}

// One threadgroup per query head. Merge four online softmax reductions.
constant uint headWidth [[function_constant(1)]];
kernel void g4_attention(device const float4 *q [[buffer(0)]],device const float4 *cache [[buffer(1)]],
    device float4 *out [[buffer(2)]],constant uint4 &cfg [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],uint local [[thread_position_in_threadgroup]]) {
    uint width=headWidth/4,stride=cfg.y/4,end=cfg.z+head/32+1;
    uint first=width==64 && end>1024 ? end-1024 : 0;
    uint lane=local%32,part=local/32,base=(head%32)/(32*width/stride)*width+lane;
    float4 query[4],acc[4]={};
    for (uint j=0;j<width/32;j++) query[j]=q[head*width+lane+32*j];
    float peak=-FLT_MAX,mass=0;
    for (uint t=first+part;t<end;t+=4) {
        uint slot=width==64 ? t%2048 : t;
        device const float4 *p=cache+slot*2*stride+base;
        float z=0;
        for (uint j=0;j<width/32;j++) z+=dot(query[j],p[32*j]);
        z=simd_sum(z);
        float high=max(z,peak),old=exp(peak-high),scale=exp(z-high);
        mass=mass*old+scale;
        for (uint j=0;j<width/32;j++) acc[j]=acc[j]*old+scale*p[stride+32*j];
        peak=high;
    }
    threadgroup float4 sums[512];
    threadgroup float peaks[4],masses[4];
    for (uint j=0;j<width/32;j++) sums[local+128*j]=acc[j];
    if (!lane) { peaks[part]=peak; masses[part]=mass; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part) return;
    float high=max(max(peaks[0],peaks[1]),max(peaks[2],peaks[3]));
    mass=0;
    for (uint j=0;j<width/32;j++) acc[j]=0;
    for (uint i=0;i<4;i++) {
        float w=exp(peaks[i]-high);
        mass+=masses[i]*w;
        for (uint j=0;j<width/32;j++) acc[j]+=w*sums[lane+32*i+128*j];
    }
    for (uint j=0;j<width/32;j++) out[head*width+lane+32*j]=acc[j]/mass;
}

kernel void g4_geglu(device float4 *pair [[buffer(0)]],constant uint &count [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i>=count) return;
    float4 x=pair[i];
    float4 z=0.7978845608f*x*(1.f+0.044715f*x*x);
    pair[i]=(x/(1.f+exp(-2.f*z)))*pair[i+count];
}

// Normalize the projection before adding the residual, then apply the layer gain.
kernel void g4_post(device float4 *x [[buffer(0)]],device const float4 *delta [[buffer(1)]],
    device const float4 *weight [[buffer(2)]],constant float &gain [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],uint local [[thread_position_in_threadgroup]]) {
    uint base=row*1344;
    float ss=0;
    for (uint j=local;j<1344;j+=128) {
        float4 v=delta[base+j];
        ss+=dot(v,v);
    }
    threadgroup float partial[4];
    ss=simd_sum(ss);
    if (!(local%32)) partial[local/32]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=rsqrt(((partial[0]+partial[1])+(partial[2]+partial[3]))/5376.f+1e-6f);
    for (uint j=local;j<1344;j+=128)
        x[base+j]=(x[base+j]+delta[base+j]*scale*weight[j])*gain;
}

inline float4 g4_scales(device const uchar *p,uint pair) {
    device const ushort *s=(device const ushort *)(p+4)+(pair&1);
    ushort a=s[0],b=s[2],c=s[4];
    ushort sc=pair<2 ? a&0x3f3f : (c&0x0f0f)|((a&0xc0c0)>>2);
    ushort mn=pair<2 ? b&0x3f3f : ((c>>4)&0x0f0f)|((b&0xc0c0)>>2);
    float2 d=float2(*(device const half2 *)p);
    float2 scale=d.x*float2(sc&255,sc>>8),sub=d.y*float2(mn&255,mn>>8);
    return float4(scale,sub);
}

// Decode four Q4_K rows together. Each lane handles 16 packed bytes,
// split into two 16-element vectors. Scale the activations once so the
// nibbles can stay at their native bit positions for all four rows.
kernel void g4_q4(device const uchar *w [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device float4 *out [[buffer(2)]],constant uint &cols [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32*4,lane=tid%32,stride=cols/256*144;
    uint block=lane/8,pair=(lane%8)/2,off=(lane%2)*4;
    w+=row*stride+144*block;
    x+=block*64+pair*16+off;
    float4 sum=0;
    for (uint col=block*256;col<cols;col+=1024,w+=576,x+=256) {
        float4 lo[4],hi[4];
        float2 bias=0;
        for (uint j=0;j<4;j++) {
            lo[j]=x[j];
            hi[j]=x[8+j];
            bias+=float2(dot(lo[j],float4(1)),dot(hi[j],float4(1)));
            lo[j]*=float4(1,1.f/256,1,1.f/256);
            hi[j]*=float4(1.f/16,1.f/4096,1.f/16,1.f/4096);
        }
        for (uint r=0;r<4;r++) {
            device const uchar *p=w+r*stride;
            float4 params=g4_scales(p,pair);
            float2 acc=0;
            for (uint j=0;j<4;j++) {
                ushort4 h=((device const ushort2 *)(p+16))[pair*8+off+j].xxyy;
                acc+=float2(dot(lo[j],float4(h&ushort4(15,3840,15,3840))),
                            dot(hi[j],float4(h&ushort4(240,61440,240,61440))));
            }
            sum[r]+=dot(acc,params.xy)-dot(bias,params.zw);
        }
    }
    float4 total=simd_sum(sum);
    if (!lane) out[row/4]=total;
}

// Reuse each packed byte and its two scale/min pairs across both
// 32-column groups. The final fragment overlaps the preceding one
// for partial tiles. Store only its new tokens.
constant uint fragments [[function_constant(0)]];
kernel void g4_prompt_q4(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint4 &shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32*8,lane=tid%32,cols=shape.x,rows=shape.y;
    uint r=(lane/16)*4+((lane/4)%2)*2+(lane%4)/2;
    uint c=((lane/8)%2)*4+(lane%2)*2;
    w+=(row+r)*(cols/256*144);
    simdgroup_float8x8 acc[3];
    for (uint t=0;t<fragments;t++) acc[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint col=0;col<cols;col+=64) {
        uint pair=col/64%4;
        device const uchar *p=w+col/256*144;
        float4 params=g4_scales(p,pair);
        for (uint j=0;j<4;j++) {
            uchar2 q=*(device const uchar2 *)(p+16+pair*32+c+j*8);
            for (uint high=0;high<2;high++) {
                float2 v=float2(high ? q>>4 : q&15)*params[high]-params[high+2];
                simdgroup_float8x8 b;
                b.thread_elements()[0]=v.x;
                b.thread_elements()[1]=v.y;
                for (uint t=0;t<fragments;t++) {
                    simdgroup_float8x8 act;
                    simdgroup_load(act,x+min(8*t,shape.z-8)*cols+col+32*high+8*j,cols,ulong2(0),true);
                    simdgroup_multiply_accumulate(acc[t],b,act,acc[t]);
                }
            }
        }
    }
    for (uint t=0;t<fragments;t++) {
        uint token=min(8*t,shape.z-8)+c;
        for (uint j=0;j<2;j++) if (token+j>=8*t)
            out[(token+j)*rows+row+r]=acc[t].thread_elements()[j];
    }
}
