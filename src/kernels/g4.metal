#include <metal_stdlib>
using namespace metal;

#ifdef G4_HALF_KV
typedef half Cache;
typedef half4 Cache4;
#else
typedef float Cache;
typedef float4 Cache4;
#endif

// Q, K and (local layers only) V occupy consecutive token matrices.
// Global layers normalize the same unrotated K twice with different gains.
kernel void g4_prepare(device float *qkv [[buffer(0)]],device Cache *cache [[buffer(1)]],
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

    float ss=0;
    for (uint j=lane;j<width;j+=32) {
        float a=qkv[src+j];
        ss+=a*a;
    }
    float inv=rsqrt(simd_sum(ss)/float(width)+1e-6f);
    if (value) {
        for (uint j=lane;j<width;j+=32) cache[dst+j]=Cache(qkv[src+j]*inv);
        return;
    }
    device const float *gain=query ? qn : kn;
    for (uint j=lane;j<width/2;j+=32) {
        uint k=j+width/2;
        float a=qkv[src+j]*inv*gain[j],b=qkv[src+k]*inv*gain[k];
        float c=angle[row*width+j],s=angle[row*width+k];
        float u=a*c-b*s,v=b*c+a*s;
        if (query) {
            qkv[dst+j]=u;
            qkv[dst+k]=v;
        } else {
            cache[dst+j]=Cache(u);
            cache[dst+k]=Cache(v);
        }
    }
}

// One threadgroup per query head. Merge four online softmax reductions.
constant uint headWidth [[function_constant(1)]];
kernel void g4_attention(device const float4 *q [[buffer(0)]],device const Cache4 *cache [[buffer(1)]],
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
        device const Cache4 *p=cache+slot*2*stride+base;
        float z=0;
        for (uint j=0;j<width/32;j++) z+=dot(query[j],float4(p[32*j]));
        z=simd_sum(z);
        float high=max(z,peak),old=exp(peak-high),scale=exp(z-high);
        mass=mass*old+scale;
        for (uint j=0;j<width/32;j++) acc[j]=acc[j]*old+scale*float4(p[stride+32*j]);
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

// Put adjacent tokens in adjacent floats for the SIMD matrix loads.
// Each thread packs one column, padding the last eight-token tile.
kernel void g4_pack_prompt(device const float *x [[buffer(0)]],device float *packed [[buffer(1)]],
    constant uint2 &shape [[buffer(2)]],uint col [[thread_position_in_grid]]) {
    uint stride=(shape.y+7)&~7u;
    for (uint t=0;t<stride;t++) packed[col*stride+t]=t<shape.y ? x[t*shape.x+col] : 0.f;
}

// Two Q4 weight tiles share each activation fragment. Keep separate
// accumulators so both eight-row tiles can stay in registers.
constant uint fragments [[function_constant(0)]];
kernel void g4_prompt_q4(device const uchar *w [[buffer(0)]],device const float2 *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint4 &shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32*16,lane=tid%32,cols=shape.x,rows=shape.y;
    uint r=(lane/16)*4+((lane/4)%2)*2+(lane%4)/2;
    uint c=((lane/8)%2)*4+(lane%2)*2;
    w+=(row+r)*(cols/256*144);
    simdgroup_float8x8 acc[3],other[3];
    for (uint t=0;t<fragments;t++) {
        acc[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        other[t]=acc[t];
    }
    for (uint col=0;col<cols;col+=64) {
        uint pair=col/64%4;
        device const uchar *p=w+col/256*144;
        device const uchar *p2=p+8*(cols/256*144);
        float4 params=g4_scales(p,pair),params2=g4_scales(p2,pair);
        for (uint j=0;j<4;j++) {
            uchar2 q=*(device const uchar2 *)(p+16+pair*32+c+j*8);
            uchar2 q2=*(device const uchar2 *)(p2+16+pair*32+c+j*8);
            for (uint high=0;high<2;high++) {
                float2 v=float2(high ? q>>4 : q&15)*params[high]-params[high+2];
                float2 v2=float2(high ? q2>>4 : q2&15)*params2[high]-params2[high+2];
                simdgroup_float8x8 b,b2;
                b2.thread_elements()[0]=v2.x;
                b2.thread_elements()[1]=v2.y;
                b.thread_elements()[0]=v.x;
                b.thread_elements()[1]=v.y;
                for (uint t=0;t<fragments;t++) {
                    simdgroup_float8x8 act;
                    uint k=col+32*high+8*j+r;
                    float2 pairX=x[k*fragments*4+4*t+c/2];
                    act.thread_elements()[0]=pairX.x;
                    act.thread_elements()[1]=pairX.y;
                    simdgroup_multiply_accumulate(acc[t],b,act,acc[t]);
                    simdgroup_multiply_accumulate(other[t],b2,act,other[t]);
                }
            }
        }
    }
    for (uint t=0;t<fragments;t++) {
        uint token=8*t+c;
        for (uint j=0;j<2;j++) if (token+j<shape.z) {
            out[(token+j)*rows+row+r]=acc[t].thread_elements()[j];
            out[(token+j)*rows+row+r+8]=other[t].thread_elements()[j];
        }
    }
}

// Q6 needs more registers for unpacking. Use one eight-row tile and
// visit each half-superblock in column order to preserve FP32 sums.
kernel void g4_prompt_q6(device const uchar *w [[buffer(0)]],device const float2 *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint4 &shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32*8,lane=tid%32,cols=shape.x,rows=shape.y;
    uint r=(lane/16)*4+((lane/4)%2)*2+(lane%4)/2;
    uint c=((lane/8)%2)*4+(lane%2)*2;
    w+=(row+r)*(cols/256*210);
    simdgroup_float8x8 acc[3];
    for (uint t=0;t<fragments;t++) acc[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint col=0;col<cols;col+=128) {
        uint h=col/128%2;
        device const uchar *p=w+col/256*210;
        device const char *s=(device const char *)(p+192)+8*h;
        float d=float(*(device const half *)(p+208));
        for (uint part=0;part<4;part++) {
            for (uint j=0;j<4;j++) {
                uchar2 lo=*(device const uchar2 *)(p+64*h+c+8*j+32*(part%2));
                uchar2 hi=*(device const uchar2 *)(p+128+32*h+c+8*j);
                uchar2 bits=(part>=2 ? lo>>4 : lo&15)|(((hi>>(2*part))&3)<<4);
                float2 v=(float2(bits)-32.f)*(d*s[2*part+j/2]);
                simdgroup_float8x8 b;
                b.thread_elements()[0]=v.x;
                b.thread_elements()[1]=v.y;
                for (uint t=0;t<fragments;t++) {
                    simdgroup_float8x8 act;
                    uint k=col+32*part+8*j+r;
                    float2 pairX=x[k*fragments*4+4*t+c/2];
                    act.thread_elements()[0]=pairX.x;
                    act.thread_elements()[1]=pairX.y;
                    simdgroup_multiply_accumulate(acc[t],b,act,acc[t]);
                }
            }
        }
    }
    for (uint t=0;t<fragments;t++) {
        uint token=8*t+c;
        for (uint j=0;j<2;j++) if (token+j<shape.z)
            out[(token+j)*rows+row+r]=acc[t].thread_elements()[j];
    }
}

// Reduce 512 scores per group, then the 512 winners of each vocabulary
// row. Carry the original ID through ties and flag nonfinite logits.
kernel void g4_top(device const float *scores [[buffer(0)]],device uint2 *peaks [[buffer(1)]],
    device int *out [[buffer(2)]],constant uint &last [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],uint tid [[thread_position_in_threadgroup]]) {
    float best=-FLT_MAX;
    uint id=UINT_MAX,bad=0;
    for (uint j=tid;j<512;j+=128) {
        uint i=group*512+j;
        uint2 pair=last ? peaks[i] : uint2(as_type<uint>(scores[i]),i%262144);
        float x=as_type<float>(pair.x);
        bad|=pair.y==UINT_MAX || (pair.x&0x7f800000u)==0x7f800000u;
        if (x>best || (x==best && pair.y<id)) { best=x; id=pair.y; }
    }
    threadgroup float values[4];
    threadgroup uint ids[4],errors[4];
    float high=simd_max(best);
    id=simd_min(best==high ? id : UINT_MAX);
    bad=simd_max(bad);
    if (!(tid%32)) {
        values[tid/32]=high;
        ids[tid/32]=id;
        errors[tid/32]=bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    for (uint j=0;j<4;j++) {
        bad|=errors[j];
        if (values[j]>high || (values[j]==high && ids[j]<id)) {
            high=values[j];
            id=ids[j];
        }
    }
    if (last) out[group]=bad ? -1 : int(id);
    else peaks[group]=uint2(as_type<uint>(high),bad ? UINT_MAX : id);
}

// BF16 draft weights are stored as raw bits so this also runs on M1.
kernel void g4_bf16(device const packed_ushort4 *w [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint &cols [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32,lane=tid%32;
    w+=row*(cols/4);
    float4 sum=0;
    for (uint j=lane;j<cols/4;j+=32)
        sum+=as_type<float4>(uint4(w[j])<<16)*x[j];
    float total=simd_sum(dot(sum,float4(1)));
    if (!lane) out[row]=total;
}

kernel void g4_draft_norm(device const float4 *x [[buffer(0)]],device const packed_float4 *weight [[buffer(1)]],
    device float4 *y [[buffer(2)]],constant float &scale [[buffer(3)]],
    constant uint &add [[buffer(4)]],uint tid [[thread_position_in_threadgroup]]) {
    float4 a=x[tid],b=x[tid+128];
    float ss=simd_sum(dot(a,a)+dot(b,b));
    threadgroup float partial[4];
    if (!(tid%32)) partial[tid/32]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=rsqrt((partial[0]+partial[1]+partial[2]+partial[3])/1024.f+1e-6f);
    a*=inv*float4(weight[tid]);
    b*=inv*float4(weight[tid+128]);
    y[tid]=add ? (y[tid]+a)*scale : a;
    y[tid+128]=add ? (y[tid+128]+b)*scale : b;
}

inline float4x4 g4_unpack6(device const uchar *base,uint h,uint j) {
    device const uchar *p=base+64*h+j;
    uchar4 a=*(device const packed_uchar4 *)p,b=*(device const packed_uchar4 *)(p+32);
    uchar4 c=*(device const packed_uchar4 *)(base+128+32*h+j);
    return float4x4(float4((a&15)|((c&3)<<4))-32.f,float4((b&15)|((c&12)<<2))-32.f,
                    float4((a>>4)|(c&48))-32.f,float4((b>>4)|((c&192)>>2))-32.f);
}

// For one or two tokens keep the activation vectors in registers and
// apply the shared Q6_K superblock multiplier after the four dot products.
constant uint q6Batch [[function_constant(2)]];
kernel void g4_q6(device const uchar *w [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint2 &shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint nr=4/q6Batch,row=tid/32*nr,lane=tid%32,cols=shape.x,rows=shape.y;
    uint block=lane/16,h=(lane/8)%2,j=4*(lane%8),stride=cols/256*210;
    w+=row*stride+210*block;
    float sum[4]={};
    for (uint col=block*256;col<cols;col+=512,w+=420) {
        float4 v[8];
        for (uint t=0;t<q6Batch;t++)
            for (uint k=0;k<4;k++) v[4*t+k]=x[(t*cols+col+128*h+j)/4+8*k];
        for (uint r=0;r<nr;r++) {
            device const uchar *base=w+r*stride;
            float4x4 vals=g4_unpack6(base,h,j);
            device const char *s=(device const char *)(base+192)+8*h+j/16;
            float d=float(*(device const half *)(base+208));
            for (uint t=0;t<q6Batch;t++) {
                float acc=0;
                for (uint k=0;k<4;k++) acc+=dot(vals[k],v[4*t+k])*s[2*k];
                sum[t*nr+r]+=acc*d;
            }
        }
    }
    for (uint t=0;t<q6Batch;t++) for (uint r=0;r<nr;r++) {
        float total=simd_sum(sum[t*nr+r]);
        if (!lane) out[t*rows+row+r]=total;
    }
}

// Transpose up to four input rows in registers so each unpacked weight
// updates every token. Short batches leave unused components zero.
constant uint verifyBatch [[function_constant(3)]];
kernel void g4_verify_q4(device const uchar *w [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint2 &shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32*4,lane=tid%32,cols=shape.x,rows=shape.y;
    uint stride=cols/256*144;
    w+=row*stride;
    float4 sum[4]={};
    uint pair=lane/8;
    for (uint col=0;col<cols;col+=256,w+=144) {
        float4x4 lo={},hi={};
        for (uint t=0;t<verifyBatch;t++) {
            uint i=(t*cols+col)/4+pair*16+lane%8;
            lo[t]=x[i];
            hi[t]=x[i+8];
        }
        lo=transpose(lo);
        hi=transpose(hi);
        for (uint r=0;r<4;r++) {
            device const uchar *p=w+r*stride;
            float4 d=g4_scales(p,pair);
            uchar4 bits=((device const uchar4 *)(p+16))[lane];
            sum[r]+=lo*(float4(bits&15)*d.x-d.z)+hi*(float4(bits>>4)*d.y-d.w);
        }
    }
    for (uint r=0;r<4;r++) {
        float4 total=simd_sum(sum[r]);
        if (!lane) for (uint t=0;t<verifyBatch;t++) out[t*rows+row+r]=total[t];
    }
}

kernel void g4_verify_q6(device const uchar *w [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint2 &shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32*4,lane=tid%32,cols=shape.x,rows=shape.y;
    uint stride=cols/256*210;
    w+=row*stride;
    float4 sum[4]={};
    uint block=lane/16,h=(lane/8)%2,j=4*(lane%8);
    w+=block*210;
    for (uint col=block*256;col<cols;col+=512,w+=420) {
        float4x4 v[4]={};
        for (uint k=0;k<4;k++) {
            for (uint t=0;t<verifyBatch;t++) v[k][t]=x[(t*cols+col+128*h+j)/4+8*k];
            v[k]=transpose(v[k]);
        }
        for (uint r=0;r<4;r++) {
            device const uchar *base=w+r*stride;
            float4x4 vals=g4_unpack6(base,h,j);
            device const char *s=(device const char *)(base+192)+8*h+j/16;
            float d=float(*(device const half *)(base+208));
            float4 acc=0;
            for (uint k=0;k<4;k++) acc+=v[k]*(vals[k]*(d*s[k*2]));
            sum[r]+=acc;
        }
    }
    for (uint r=0;r<4;r++) {
        float4 total=simd_sum(sum[r]);
        if (!lane) for (uint t=0;t<verifyBatch;t++) out[t*rows+row+r]=total[t];
    }
}
