#include <metal_stdlib>
using namespace metal;

// GGML superblocks. Each SIMD lane reads the same column in successive
// 32-column groups. Keep weights in the checkpoint's packed layout.
inline float fp16_at(device const uchar *p) {
    return float(*(device const half *)p);
}

// Each adjacent pair of Q4_K groups shares 32 packed bytes. Decode both
// scale/min pairs with aligned 16-bit reads from the superblock header.
inline float4 q4_scales(device const uchar *p,uint pair) {
    device const ushort *s=(device const ushort *)(p+4)+(pair&1);
    ushort a=s[0],b=s[2],c=s[4];
    ushort sc=pair<2 ? a&0x3f3f : (c&0x0f0f)|((a&0xc0c0)>>2);
    ushort mn=pair<2 ? b&0x3f3f : ((c>>4)&0x0f0f)|((b&0xc0c0)>>2);
    float2 d=float2(*(device const half2 *)p);
    float2 scale=d.x*float2(sc&255,sc>>8),sub=d.y*float2(mn&255,mn>>8);
    return float4(scale,sub);
}

// Each high byte completes four nibbles spaced 32 columns apart.
inline float4x4 unpack6(device const uchar *base,uint h,uint j) {
    device const uchar *p=base+64*h+j;
    uchar4 a=*(device const packed_uchar4 *)p,b=*(device const packed_uchar4 *)(p+32);
    uchar4 c=*(device const packed_uchar4 *)(base+128+32*h+j);
    return float4x4(float4((a&15)|((c&3)<<4))-32.f,float4((b&15)|((c&12)<<2))-32.f,
                    float4((a>>4)|(c&48))-32.f,float4((b>>4)|((c&192)>>2))-32.f);
}

constant uint format [[function_constant(0)]];
constant uint batch [[function_constant(1)]];
constant uint rows_per_simd [[function_constant(2)]];
kernel void packed_rows(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],constant uint4 *jobs [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32,lane=tid%32;
    uint4 shape=jobs[0];
    if (shape.w>1) {
        // Matrices with the same input, stride and quantization share a
        // grid. A SIMD group always stays within a single matrix.
        uint index=1;
        while (index<shape.w && row>=jobs[index].x) index++;
        uint4 job=jobs[index];
        row-=job.y;
        shape.x=(job.x-job.y)*rows_per_simd;
        w+=ulong(job.z)*16;
        out+=job.w;
    }
    // Each SIMD group multiplies sixteen packed output rows by up to
    // three eight-token blocks. Apple matrix lanes own adjacent pairs
    // in the same row of an 8x8 fragment.
    if (rows_per_simd==16) {
        row*=16;
        if (row>=shape.x) return;
        uint r=(lane/16)*4+((lane/4)%2)*2+(lane%4)/2;
        uint c=((lane/8)%2)*4+(lane%2)*2;
        w+=(row+r)*shape.z;
        simdgroup_float8x8 acc[6];
        for (uint t=0;t<2*((batch+7)/8);t++)
            acc[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        // Stage two Q8_0 blocks, a Q4_K pair or half a Q6_K superblock.
        // Each packed byte and scale is read once per lane. Consume the
        // fragments in column order to preserve FP32 accumulation order.
        const uint width=format==14 ? 128 : 64;
        for (uint col=0;col<shape.y;col+=width) {
            float4 params[2];
            uchar2 packed[2][4];
            uchar2 low[2][8],highBits[2][4];
            float scales[2][8];
            char2 q8[2][8];
            if (format==8) {
                for (uint u=0;u<2;u++) {
                    device const uchar *p=w+u*8*shape.z+col/32*34;
                    for (uint j=0;j<width/32;j++) {
                        scales[u][j]=fp16_at(p+34*j);
                        for (uint v=0;v<4;v++)
                            q8[u][4*j+v]=*(device const char2 *)(p+34*j+2+c+8*v);
                    }
                }
            } else if (format==14) {
                uint h=col/128%2;
                for (uint u=0;u<2;u++) {
                    device const uchar *p=w+u*8*shape.z+col/256*210;
                    for (uint j=0;j<8;j++) {
                        low[u][j]=*(device const uchar2 *)(p+64*h+c+8*j);
                        scales[u][j]=fp16_at(p+208)*((device const char *)(p+192))[8*h+j];
                    }
                    for (uint j=0;j<4;j++)
                        highBits[u][j]=*(device const uchar2 *)(p+128+32*h+c+8*j);
                }
            } else {
                uint pair=col/64%4;
                for (uint u=0;u<2;u++) {
                    device const uchar *p=w+u*8*shape.z+col/256*144;
                    params[u]=q4_scales(p,pair);
                    for (uint j=0;j<4;j++)
                        packed[u][j]=*(device const uchar2 *)(p+16+pair*32+c+8*j);
                }
            }
            for (uint k=0;k<width;k+=8) {
                simdgroup_float8x8 a[3];
                for (uint t=0;t<(batch+7)/8;t++)
                    simdgroup_load(a[t],x+min(t*8,max(batch,8u)-8u)*shape.y+col+k,shape.y,ulong2(0),true);
                for (uint u=0;u<2;u++) {
                    float2 v;
                    if (format==8) {
                        v=float2(q8[u][k/8])*scales[u][k/32];
                    } else if (format==12) {
                        uint high=k/32;
                        uchar2 bits=packed[u][k/8%4];
                        v=float2(high ? bits>>4 : bits&15)*params[u][high]-params[u][high+2];
                    } else {
                        uchar2 lo=low[u][k/8%8],hi=highBits[u][k/8%4];
                        uchar2 q=(k>=64 ? lo>>4 : lo&15)|(((hi>>(2*(k/32)))&3)<<4);
                        v=(float2(q)-32.f)*scales[u][k/16];
                    }
                    simdgroup_float8x8 b;
                    b.thread_elements()[0]=v.x;
                    b.thread_elements()[1]=v.y;
                    for (uint t=0;t<(batch+7)/8;t++)
                        simdgroup_multiply_accumulate(acc[t*2+u],b,a[t],acc[t*2+u]);
                }
            }
        }
        // Store only valid columns. Short batches have padded inputs;
        // larger ones overlap the last two fragments at a partial tile.
        for (uint t=0;t<(batch+7)/8;t++) {
            uint token=min(t*8,max(batch,8u)-8u)+c;
            for (uint j=0;j<2;j++) if (token+j>=8*t && token+j<batch)
                for (uint u=0;u<2;u++) out[(token+j)*shape.x+row+r+8*u]=acc[t*2+u].thread_elements()[j];
        }
        return;
    }
    // A SIMD group shares each activation vector across four output
    // rows. All Qwen projections here have a multiple of four rows.
    if (format==8) {
        row*=4;
        if (row>=shape.x) return;
        float4 acc[FLASH_METAL_ROWS]={};
        w+=row*shape.z+34*(lane/8);
        for (uint col=0;col<shape.y;col+=128,w+=136) {
            float4 a[4];
            for (uint r=0;r<4;r++) {
                device const uchar *p=w+r*shape.z;
                a[r]=float4(*(device const packed_char4 *)(p+2+4*(lane%8)))*fp16_at(p);
            }
            for (uint t=0;t<batch;t++) {
                float4 v=((device const float4 *)x)[(t*shape.y+col)/4+lane];
                acc[t]+=float4(dot(a[0],v),dot(a[1],v),dot(a[2],v),dot(a[3],v));
            }
        }
        for (uint t=0;t<batch;t++) {
            float4 total=simd_sum(acc[t]);
            if (!lane) *(device float4 *)(out+t*shape.x+row)=total;
        }
        return;
    }
    // A lane shares the scaled activations and their sums across four
    // rows. Leave the quantized nibbles in place and compensate for
    // their bit positions in the activation factors.
    if (format==12 && batch==1) {
        row*=4;
        if (row>=shape.x) return;
        uint cols=shape.y,stride=shape.z;
        device const float4 *v=(device const float4 *)x;
        uint block=lane/8,pair=(lane%8)/2,off=(lane%2)*4;
        w+=row*stride+144*block;
        v+=block*64+pair*16+off;
        float4 sum=0;
        for (uint col=block*256;col<cols;col+=1024,w+=576,v+=256) {
            float4 lo[4],hi[4];
            float2 bias=0;
            for (uint j=0;j<4;j++) {
                lo[j]=v[j];
                hi[j]=v[8+j];
                bias+=float2(dot(lo[j],float4(1)),dot(hi[j],float4(1)));
                lo[j]*=float4(1,1.f/256,1,1.f/256);
                hi[j]*=float4(1.f/16,1.f/4096,1.f/16,1.f/4096);
            }
            for (uint r=0;r<4;r++) {
                device const uchar *p=w+r*stride;
                float4 params=q4_scales(p,pair);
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
        if (!lane) *(device float4 *)(out+row)=total;
        return;
    }
    if (format==12) {
        // For two to four rows, transpose the activations in registers
        // so each unpacked weight updates every token at once.
        row*=4;
        if (row>=shape.x) return;
        w+=row*shape.z;
        uint pair=lane/8;
        float4 sum[4]={};
        for (uint col=0;col<shape.y;col+=256,w+=144) {
            float4x4 lo={},hi={};
            for (uint t=0;t<batch;t++) {
                device const float4 *v=(device const float4 *)(x+t*shape.y+col)+pair*16+lane%8;
                lo[t]=v[0];
                hi[t]=v[8];
            }
            lo=transpose(lo);
            hi=transpose(hi);
            for (uint r=0;r<4;r++) {
                device const uchar *p=w+r*shape.z;
                float4 d=q4_scales(p,pair);
                uchar4 bits=((device const uchar4 *)(p+16))[lane];
                sum[r]+=lo*(float4(bits&15)*d.x-d.z)+hi*(float4(bits>>4)*d.y-d.w);
            }
        }
        for (uint r=0;r<4;r++) {
            float4 total=simd_sum(sum[r]);
            if (!lane) for (uint t=0;t<batch;t++) out[t*shape.x+row+r]=total[t];
        }
        return;
    }
    // Q6_K lanes share the input across up to four weight rows.
    // For three or four tokens, transpose each input column into
    // a vector. Smaller batches use scalar dot products.
    row*=rows_per_simd;
    if (row>=shape.x) return;
    uint block=lane/16,h=(lane/8)%2,j=4*(lane%8);
    w+=row*shape.z+block*210;
    float4 sum[4]={};
    for (uint col=block*256;col<shape.y;col+=512,w+=420) {
        float4x4 v[4]={};
        for (uint k=0;k<4;k++) {
            for (uint t=0;t<batch;t++)
                v[k][t]=*(device const float4 *)(x+t*shape.y+col+128*h+j+32*k);
            if (batch>2) v[k]=transpose(v[k]);
        }
        for (uint r=0;r<rows_per_simd;r++) {
            device const uchar *base=w+r*shape.z;
            float4x4 vals=unpack6(base,h,j);
            device const char *s=(device const char *)(base+192)+8*h+j/16;
            float d=fp16_at(base+208);
            if (batch<=2) {
                for (uint t=0;t<batch;t++) {
                    float acc=0;
                    for (uint k=0;k<4;k++) acc+=dot(vals[k]*(d*s[k*2]),v[k][t]);
                    sum[r][t]+=acc;
                }
            } else {
                float4 acc=0;
                for (uint k=0;k<4;k++) acc+=v[k]*(vals[k]*(d*s[k*2]));
                sum[r]+=acc;
            }
        }
    }
    for (uint r=0;r<rows_per_simd;r++) {
        for (uint t=0;t<batch;t++) {
            float total=simd_sum(sum[r][t]);
            if (!lane) out[t*shape.x+row+r]=total;
        }
    }
}

// One SIMD group owns a recurrent row across the entire prompt tile.
// Each lane retains the same four columns used by the Chapel reduction.
kernel void recurrent_row(device float *banks [[buffer(0)]],
    device const float *qkv [[buffer(1)]],device float *out [[buffer(2)]],
    device const float *params [[buffer(3)]],constant uint *plan [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint row=tid/32, lane=tid%32, head=row/128;
    uint offset=3*8192+row*128+lane;
    float state[4];
    for (uint j=0;j<4;j++) state[j]=banks[plan[1]+offset+32*j];
    for (uint t=0;t<plan[0];t++) {
        device const float *x=qkv+t*8192;
        uint base=(head%16)*128+lane;
        float q[4],k[4],partial;
        for (uint j=0;j<4;j++) {
            q[j]=x[base+32*j];
            k[j]=x[2048+base+32*j];
        }
        uint64_t before[]={uint64_t(state),uint64_t(k),uint64_t(&partial),1};
        cf_read(before,0,1);
        device const float *p=params+t*128+3*head;
        float coeff[]={p[0],p[1],p[2],x[4096+row],simd_sum(partial)};
        uint64_t update[]={uint64_t(state),uint64_t(k),uint64_t(coeff),uint64_t(state),4};
        cf_delta(update,0,1);
        uint64_t after[]={uint64_t(state),uint64_t(q),uint64_t(&partial),1};
        cf_read(after,0,1);
        float value=simd_sum(partial);
        if (!lane) out[t*4096+row]=value;
        // Shared scratch holds transient convolution history only.
        if (plan[t+2]!=plan[FLASH_METAL_ROWS+2])
            for (uint j=0;j<4;j++) banks[plan[t+2]+offset+32*j]=state[j];
    }
}

kernel void swiglu(device const float *gate [[buffer(0)]],device const float *up [[buffer(1)]],
    device float *result [[buffer(2)]],uint tid [[thread_position_in_grid]],uint count [[threads_per_grid]]) {
    uint64_t args[]={uint64_t(gate),uint64_t(up),uint64_t(result),count};
    cf_swiglu(args,tid,count,128,32);
}

kernel void convolve(device float *x [[buffer(0)]],device float *banks [[buffer(1)]],
    constant uint *plan [[buffer(2)]],device const float *filter [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    for (uint t=0;t<plan[0];t++,x+=8192) {
        device float *prev=banks+plan[t+1];
        device float *next=banks+plan[t+2];
        float raw=x[i];
        uint64_t args[]={uint64_t(x),uint64_t(prev),uint64_t(filter),uint64_t(x),8192};
        cf_conv(args,i,8192,128,32);
        // Consume the old history before shifting it in place.
        next[3*i]=prev[3*i+1];
        next[3*i+1]=prev[3*i+2];
        next[3*i+2]=raw;
    }
}

kernel void coefficients(device const float *x [[buffer(0)]],device const float *rates [[buffer(1)]],
    device const float *alpha [[buffer(2)]],device const float *bias [[buffer(3)]],
    device const float *a [[buffer(4)]],device float *params [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    uint t=tid/1024;
    x+=t*8192;
    rates+=t*32;
    alpha+=t*32;
    params+=t*128;
    uint h=tid/32%32, i=(h%16)*128+4*(tid%32);
    float4 q=*(device const float4 *)(x+i), k=*(device const float4 *)(x+2048+i);
    float qs=rsqrt(128.f*(simd_sum(dot(q,q))+1e-6f)),ks=rsqrt(simd_sum(dot(k,k))+1e-6f);
    if (tid%32==0) {
        float z=alpha[h]+bias[h];
        params[3*h]=ks;
        params[3*h+1]=exp(a[h]*(z>20.f ? z : log(1.f+exp(z))));
        params[3*h+2]=1.f/(1.f+exp(-rates[h]));
        params[96+h]=qs;
    }
}

kernel void normalize_delta(device float4 *y [[buffer(0)]],device const float4 *w [[buffer(1)]],
    device const float *params [[buffer(2)]],device const float *gate [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    float4 a=y[i]*params[128*(i/1024)+96+i/32%32];
    float scale=rsqrt(simd_sum(dot(a,a))/128.f+1e-6f);
    y[i]=(a*scale)*w[i%32];
    // This lane owns four consecutive channels. Apply the Chapel gate
    // in place before the next projection reads the normalized values.
    uint64_t args[]={uint64_t(gate+4*i),uint64_t(y+i),uint64_t(y+i),4};
    cf_swiglu(args,0,1,1,1);
}

// One threadgroup per Qwen3.5 residual row. All lanes finish reading
// the updated residual before the normalized input is consumed.
kernel void residual_norm(device float4 *x [[buffer(0)]],device const float4 *delta [[buffer(1)]],
    device float4 *h [[buffer(2)]],device const float4 *weight [[buffer(3)]],
    constant uint *cfg [[buffer(4)]],uint row [[threadgroup_position_in_grid]],
    uint local [[thread_position_in_threadgroup]]) {
    uint width=cfg[0]/4, base=row*width;
    float ss=0;
    for (uint j=local;j<width;j+=128) {
        float4 v=x[base+j];
        if (cfg[1]) x[base+j]=v=v+delta[base+j];
        ss+=dot(v,v);
    }
    if (!cfg[2]) return;
    threadgroup float partial[4];
    ss=simd_sum(ss);
    if (!(local%32)) partial[local/32]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=rsqrt(((partial[0]+partial[1])+(partial[2]+partial[3]))/float(cfg[0])+1e-6f);
    for (uint j=local;j<width;j+=128) h[base+j]=(x[base+j]*scale)*weight[j];
}

// One SIMD group per 256-wide head. Rotate the first 64 elements
// and cache only K and V in half precision. Q's second half is its gate.
kernel void prepare_qkv(device float *q [[buffer(0)]],device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],device half *kv [[buffer(3)]],
    device const float *qn [[buffer(4)]],device const float *kn [[buffer(5)]],
    device const float *angle [[buffer(6)]],uint tid [[thread_position_in_grid]]) {
    uint lane=tid%32, row=tid/640, head=tid/32%20;
    bool query=head<16;
    uint offset=query ? (row*16+head)*512 : (row*4+head-16)*256;
    device const float *x=query ? q+offset : k+offset;
    device const float *weight=query ? qn : kn;
    float a[8],ss=0;
    for (uint j=0;j<8;j++) {
        a[j]=x[lane+j*32];
        ss+=a[j]*a[j];
    }
    float inv=rsqrt(simd_sum(ss)/256.f+1e-6f);
    for (uint j=0;j<8;j++) a[j]=(a[j]*inv)*weight[lane+j*32];
    float c=angle[64*row+lane],s=angle[64*row+32+lane],first=a[0];
    a[0]=c*first-s*a[1];
    a[1]=c*a[1]+s*first;
    for (uint j=0;j<8;j++) {
        uint i=offset+lane+j*32;
        if (query) q[i]=a[j];
        else {
            kv[row*1024+i]=half(a[j]);
            kv[row*1024+i+1024]=half(v[i]);
        }
    }
}

// Split each causal attention scan across eight SIMD groups, then merge
// their softmax numerators and denominators at a shared maximum.
kernel void causal_attention(device const float4 *q [[buffer(0)]],
    device const half4 *kv [[buffer(1)]],device float4 *out [[buffer(2)]],
    constant uint2 &scan [[buffer(3)]],uint group [[threadgroup_position_in_grid]],
    uint local [[thread_position_in_threadgroup]]) {
    uint head=group/scan.y, split=group%scan.y;
    uint lane=local%32, part=local/32, visible=scan.x+head/16+1;
    q+=head*128+lane;
    float4 qa=q[0],qb=q[32],a=0,b=0;
    float peak=-FLT_MAX,mass=0;
    for (uint t=split*8+part;t<visible;t+=8*scan.y) {
        device const half4 *p=kv+t*512+(head%16/4)*64+lane;
        float z=simd_sum(dot(qa,float4(p[0]))+dot(qb,float4(p[32])))/16.f;
        float high=max(z,peak),old=exp(peak-high),scale=exp(z-high);
        mass=mass*old+scale;
        a=a*old+scale*float4(p[256]);
        b=b*old+scale*float4(p[288]);
        peak=high;
    }
    threadgroup float4 sums[512];
    threadgroup float peaks[8],masses[8];
    sums[local]=a;
    sums[local+256]=b;
    if (!lane) { peaks[part]=peak; masses[part]=mass; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part) return;
    float high=peaks[0];
    for (uint j=1;j<8;j++) high=max(high,peaks[j]);
    a=0; b=0; mass=0;
    for (uint j=0;j<8;j++) {
        float w=exp(peaks[j]-high);
        a+=sums[j*32+lane]*w;
        b+=sums[j*32+lane+256]*w;
        mass+=masses[j]*w;
    }
    if (scan.y>1) {
        out+=group*65;
        out[lane]=a;
        out[lane+32]=b;
        if (!lane) out[64]=float4(high,mass,0,0);
        return;
    }
    out[head*64+lane]=(a/mass)/(1.f+exp(-q[64]));
    out[head*64+lane+32]=(b/mass)/(1.f+exp(-q[96]));
}

// Combine independent softmax partitions before applying the gate.
kernel void merge_attention(device const float4 *q [[buffer(0)]],
    device const float4 *partials [[buffer(1)]],device float4 *out [[buffer(2)]],
    constant uint2 &scan [[buffer(3)]],uint tid [[thread_position_in_grid]]) {
    uint head=tid/32,lane=tid%32;
    partials+=head*scan.y*65;
    float high=-FLT_MAX;
    for (uint j=0;j<scan.y;j++) high=max(high,partials[j*65+64].x);
    float4 a=0,b=0;
    float mass=0;
    for (uint j=0;j<scan.y;j++) {
        float4 p=partials[j*65+64];
        float w=exp(p.x-high);
        a+=partials[j*65+lane]*w;
        b+=partials[j*65+lane+32]*w;
        mass+=p.y*w;
    }
    q+=head*128+lane;
    out[head*64+lane]=(a/mass)/(1.f+exp(-q[64]));
    out[head*64+lane+32]=(b/mass)/(1.f+exp(-q[96]));
}

// Reduce each 256-token block to an ordered score and its first index.
// Integer keys keep the finite check valid under Metal fast math. Map
// both signed zeros to zero and every nonfinite score to an error key.
kernel void greedy_peak(device const uint *scores [[buffer(0)]],
    device int2 *pairs [[buffer(1)]],constant uint &groups [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint group=tid/32,lane=tid%32;
    if (group>=groups) return;
    int keys[8],peak;
    for (uint j=0;j<8;j++) {
        uint bits=scores[group*256+lane+j*32];
        int mag=int(bits&0x7fffffffu);
        keys[j]=mag>=0x7f800000 ? 0x7fffffff : (bits>>31 ? -mag : mag);
    }
    uint64_t args[]={uint64_t(keys),uint64_t(&peak),1};
    cf_peak(args,0,1);
    int top=simd_max(peak);
    uint index=256;
    for (uint j=0;j<8;j++) if (keys[j]==top) index=min(index,j*32+lane);
    index=simd_min(index);
    if (!lane) pairs[group]=int2(top,index);
}
