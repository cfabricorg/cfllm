#include <metal_stdlib>
using namespace metal;

// Adjacent rows share each pair of activation loads. Each lane
// expands four split E2M1 pairs with parallel 16-bit masks. The two
// halves of each uint hold bytes 0 and 2, then 1 and 3.
template<bool paired, uint rows, typename T>
inline void accumulate_rows(device const uchar *w, device const float *x, uint lane,
    uint stride, thread T &sum, thread T &other) {
    device const float4 *input=(device const float4 *)x;
    uint j=lane%4;
    for (uint b=lane/4;b<90;b+=8) {
        float4 x0=input[b*8+j], x1=input[b*8+j+4], y0, y1;
        if (paired) {
            y0=input[stride+b*8+j];
            y1=input[stride+b*8+j+4];
        }
        for (uint r=0;r<rows;r++) {
            device const uchar *p=w+r*1530+17*b;
            uint v=as_type<uint>(uchar4(*(device const packed_uchar4 *)(p+1+4*j)));
            // Align each packed byte with the high byte of a half.
            // The upper nibble's sign is already in bit 15.
            uint2 m=uint2(v<<8,v);
            uint2 lo=((m<<1)&0x0e000e00)|((m<<4)&0x80008000);
            uint2 hi=((m>>3)&0x0e000e00)|(m&0x80008000);
            // Half values are E2M1 times 2^-14. Restore the exponent once
            // per block and preserve the original dot product order.
            float4 a=float4(as_type<half4>(lo)).xzyw, c=float4(as_type<half4>(hi)).xzyw;
            float scale=as_type<float>((uint(p[0])+14)<<23);
            sum[r]+=(dot(a,x0)+dot(c,x1))*scale;
            if (paired) other[r]+=(dot(a,y0)+dot(c,y1))*scale;
        }
    }
}

template<bool paired>
inline float4 project_rows(device const uchar *w, device const float *x, uint lane,
    uint stride, thread float4 &second) {
    float4 sum=0, other=0;
    accumulate_rows<paired,4>(w,x,lane,stride,sum,other);
    if (paired) second=simd_sum(other);
    return simd_sum(sum);
}

inline float4 project(device const uchar *w, device const float *x, uint lane) {
    float4 unused;
    return project_rows<false>(w,x,lane,0,unused);
}

inline float4 activate(float4 g,float4 u,device const float *gb,device const float *ub) {
    g=min(7.f,g+float4(*(device const packed_float4 *)gb));
    u=clamp(u+float4(*(device const packed_float4 *)ub),-7.f,7.f);
    return (u+1)*g/(1+exp(-1.702f*g));
}

kernel void gate_up(device const uchar *gate [[buffer(0)]], device const uchar *up [[buffer(1)]],
    device const float *gb [[buffer(2)]], device const float *ub [[buffer(3)]],
    device const float *x [[buffer(4)]], device const uint *ids [[buffer(5)]],
    device float *hidden [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
    uint tid=gid.x;
    x+=gid.y*2880; ids+=gid.y*4; hidden+=gid.y*11520;
    uint i=tid/32*4, lane=tid%32, r=ids[i/2880]*2880+i%2880;
    float4 g=project(gate+r*1530,x,lane);
    float4 u=project(up+r*1530,x,lane);
    if (!lane) *(device float4 *)(hidden+i)=activate(g,u,gb+r,ub+r);
}

// Consecutive occurrences of each expert form a pair, even when the
// rank changes. Return -1 for a partner whose output is already owned,
// the current token for a singleton, or the next token for a pair.
inline int expert_peer(device const uint *ids,uint expert,uint row,uint rows) {
    uint mask=0;
    for (uint t=0;t<rows;t++) {
        if (any(((device const uint4 *)ids)[t]==expert)) mask|=1u<<t;
    }
    if (popcount(mask&((1u<<row)-1))&1) return -1;
    uint next=mask&(~0u<<(row+1));
    return next ? ctz(next) : row;
}

inline uint expert_rank(device const uint *ids,uint expert) {
    for (uint k=1;k<4;k++) if (ids[k]==expert) return k;
    return 0;
}

kernel void gate_batch(device const uchar *gate [[buffer(0)]],device const uchar *up [[buffer(1)]],
    device const float *gb [[buffer(2)]],device const float *ub [[buffer(3)]],
    device const float *x [[buffer(4)]],device const uint *ids [[buffer(5)]],
    device float *hidden [[buffer(6)]],uint3 gid [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
    uint i=gid.x/32*4, lane=gid.x%32, expert=ids[gid.y*4+i/2880];
    int peer=expert_peer(ids,expert,gid.y,grid.y);
    if (peer<0) return;
    uint r=expert*2880+i%2880;
    x+=gid.y*2880;
    float4 g,u;
    if (uint(peer)!=gid.y) {
        uint stride=(peer-gid.y)*720;
        float4 ga,ua;
        g=project_rows<true>(gate+r*1530,x,lane,stride,ga);
        u=project_rows<true>(up+r*1530,x,lane,stride,ua);
        if (!lane) {
            uint slot=expert_rank(ids+peer*4,expert);
            uint offset=peer*11520+slot*2880+i%2880;
            *(device float4 *)(hidden+offset)=activate(ga,ua,gb+r,ub+r);
        }
    } else {
        g=project(gate+r*1530,x,lane);
        u=project(up+r*1530,x,lane);
    }
    if (!lane) *(device float4 *)(hidden+gid.y*11520+i)=activate(g,u,gb+r,ub+r);
}

// Project the matching hidden rows together. Different threadgroups
// own the four ranks, so mix them only after all peer stores complete.
kernel void down_batch(device const uchar *down [[buffer(0)]],device const float *bias [[buffer(1)]],
    device const float *hidden [[buffer(2)]],device const uint *ids [[buffer(3)]],
    device float4 *parts [[buffer(7)]],uint3 gid [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
    uint tile=gid.x/32, lane=gid.x%32, slot=gid.y*4+tile/720, expert=ids[slot];
    int peer=expert_peer(ids,expert,gid.y,grid.y);
    if (peer<0) return;
    uint i=tile%720, r=expert*2880+i*4;
    float4 d;
    if (uint(peer)!=gid.y) {
        uint other=peer*4+expert_rank(ids+peer*4,expert);
        float4 second;
        d=project_rows<true>(down+r*1530,hidden+slot*2880,lane,(other-slot)*720,second);
        if (!lane) parts[other*720+i]=second+float4(*(device const packed_float4 *)(bias+r));
    } else d=project(down+r*1530,hidden+slot*2880,lane);
    if (!lane) parts[slot*720+i]=d+float4(*(device const packed_float4 *)(bias+r));
}

kernel void down_reduce(device const float *scores [[buffer(4)]],
    device const float4 *x [[buffer(5)]],device float4 *out [[buffer(6)]],
    device const float4 *parts [[buffer(7)]],uint3 gid [[thread_position_in_grid]]) {
    uint i=gid.y*720+gid.x;
    float4 sum=x[i];
    for (uint j=0;j<4;j++) sum+=scores[gid.y*4+j]*parts[(gid.y*4+j)*720+gid.x];
    out[i]=sum;
}

kernel void down_mix(device const uchar *down [[buffer(0)]], device const float *bias [[buffer(1)]],
    device const float *hidden [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device const float *scores [[buffer(4)]], device const float *x [[buffer(5)]],
    device float *out [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    uint tile=group.x;
    hidden+=group.y*11520; ids+=group.y*4; scores+=group.y*4;
    x+=group.y*2880; out+=group.y*2880;
    // All four selected experts contribute to the same tile of output rows.
    threadgroup float4 partial[4];
    uint i=tile*4, lane=tid%32, k=tid/32;
    uint r=ids[k]*2880+i;
    float4 d=project(down+r*1530,hidden+k*2880,lane);
    if (!lane) partial[k]=d+float4(*(device const packed_float4 *)(bias+r));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        float4 sum=*(device const float4 *)(x+i);
        for (uint j=0;j<4;j++) sum+=scores[j]*partial[j];
        *(device float4 *)(out+i)=sum;
    }
}

// Compute one sum per SIMD group, then combine the partials.
inline float rms_scale(device const float *x, threadgroup float *parts, uint tid, uint width) {
    float sum=0;
    for (uint i=tid;i<2880;i+=width) sum+=x[i]*x[i];
    sum=simd_sum(sum);
    uint lane=tid%32;
    if (!lane) parts[tid/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=simd_sum(lane<width/32 ? parts[lane] : 0.f);
    return rsqrt(total/2880+1e-5f);
}

kernel void rms(device const float *x [[buffer(0)]],device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],uint tid [[thread_index_in_threadgroup]],
    uint3 size [[threads_per_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    uint width=size.x;
    x+=group.y*2880; y+=group.y*2880;
    threadgroup float parts[32];
    float scale=rms_scale(x,parts,tid,width);
    for (uint i=tid;i<2880;i+=width) y[i]=x[i]*scale*w[i];
}

kernel void route(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],device uint *ids [[buffer(3)]],
    device float *scores [[buffer(4)]],device const float *gain [[buffer(5)]],
    device float *norm [[buffer(6)]],uint tid [[thread_index_in_threadgroup]],
    uint3 size [[threads_per_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    uint width=size.x;
    x+=group.y*2880; ids+=group.y*4; scores+=group.y*4;
    // Keep the normalized row local for all 32 router dots. The expert
    // projection consumes the same FP32 values in the next dispatch.
    norm+=group.y*2880;
    threadgroup float parts[32], row[2880], logits[32];
    float scale=rms_scale(x,parts,tid,width);
    for (uint i=tid;i<2880;i+=width) {
        float value=x[i]*scale*gain[i];
        row[i]=value;
        norm[i]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane=tid%32;
    for (uint e=tid/32;e<32;e+=width/32) {
        float s=0;
        #pragma unroll 15
        for (uint i=lane;i<2880;i+=32) s+=row[i]*w[e*2880+i];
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

// Interleave token groups for the same weight tile. Adjacent threadgroups
// read identical matrix rows while the activations stay token-specific.
inline uint2 tile_position(uint3 gid,uint3 grid) {
    uint flat=gid.y*grid.x+gid.x;
    return uint2((flat/128/grid.y)*128+gid.x%128,flat/128%grid.y);
}

// Use the Chapel helper with native Metal buffer bindings. Each SIMD
// group processes four rows. The generated grid loop handles scalar tails.
kernel void linear(device const ushort *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], device const float *bias [[buffer(3)]],
    device const float *residual [[buffer(4)]], constant uint &cols [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    uint2 tile=tile_position(gid,grid);
    uint tid=tile.x, threads=grid.x;
    uint rows=threads/32*4;
    x+=tile.y*cols; y+=tile.y*rows;
    if (cols==4096) residual+=tile.y*rows;
    uint64_t args[]={uint64_t(x),uint64_t(w),uint64_t(bias),uint64_t(residual),
                     uint64_t(y),threads/32*4,cols};
    cf_mlx_0(args,tid,threads,128,32);
}

// Each SIMD group belongs to exactly one projection. Dispatch all
// three together so the small K and V matrices share the Q grid.
kernel void qkv(device const float *x [[buffer(0)]],device const float *zero [[buffer(1)]],
    device const ushort *qw [[buffer(2)]],device const ushort *kw [[buffer(3)]],
    device const ushort *vw [[buffer(4)]],device const float *qb [[buffer(5)]],
    device const float *kb [[buffer(6)]],device const float *vb [[buffer(7)]],
    device float *q [[buffer(8)]],device float *k [[buffer(9)]],device float *v [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    uint2 tile=tile_position(gid,grid);
    uint tid=tile.x;
    x+=tile.y*2880; q+=tile.y*4096; k+=tile.y*512; v+=tile.y*512;
    bool query=tid<4096*8, key=tid<4608*8;
    uint rows=query ? 4096 : 512;
    uint64_t args[]={uint64_t(x),uint64_t(query?qw:key?kw:vw),uint64_t(query?qb:key?kb:vb),
        uint64_t(zero),uint64_t(query?q:key?k:v),rows,2880};
    cf_mlx_0(args,tid-(query?0:key?4096:4608)*8,rows*8,128,32);
}

// Fragment stores in the matrix experiment require a separate bias pass.
// The ordinary Chapel vector kernel applies bias before its only store.
#ifdef CFABRIC_SIMDGROUP_MATRIX
#define CFLLM_SPLIT_BIAS 1
#endif
constant uint batchWidth [[function_constant(0)]];
// Single tokens use the vector kernels. Reserve width one here for
// the shared pair of pipelines handling irregular prompt tails.
constant bool variableRows = batchWidth == 1;
kernel void qkv_batch(device const float *x [[buffer(0)]],
    device const ushort *qw [[buffer(2)]],device const ushort *kw [[buffer(3)]],
    device const ushort *vw [[buffer(4)]],device const float *qb [[buffer(5)]],
    device const float *kb [[buffer(6)]],device const float *vb [[buffer(7)]],
    device float *q [[buffer(8)]],device float *k [[buffer(9)]],device float *v [[buffer(10)]],
    constant uint &live [[buffer(11), function(variableRows)]],
    uint3 gid [[thread_position_in_grid]],uint3 grid [[threads_per_grid]]) {
    uint inputs=variableRows ? live : batchWidth;
    // Keep each projection's row range contiguous within a token block.
    // CFabric partitions the inputs when given several complete row grids.
    uint tid=gid.x;
    bool query=tid<4096*8, key=tid<4608*8;
    uint rows=query ? 4096 : 512;
    uint rowTid=tid-(query?0:key?4096:4608)*8;
#ifdef CFLLM_SPLIT_BIAS
    uint64_t args[]={uint64_t(x),uint64_t(query?qw:key?kw:vw),
        uint64_t(query?q:key?k:v),rows,2880,inputs};
    cf_batch(args,rowTid+gid.y*rows*8,grid.y*rows*8,128,32);
#else
    uint64_t args[]={uint64_t(x),uint64_t(query?qw:key?kw:vw),uint64_t(query?qb:key?kb:vb),
        uint64_t(query?q:key?k:v),rows,2880,inputs};
    cf_bias(args,rowTid+gid.y*rows*8,grid.y*rows*8,128,32);
#endif
}

kernel void qkv_bias(device const float *qb [[buffer(5)]],device const float *kb [[buffer(6)]],
    device const float *vb [[buffer(7)]],device float *q [[buffer(8)]],
    device float *k [[buffer(9)]],device float *v [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint i=gid.x, t=gid.y;
    if (i<4096) q[t*4096+i]+=qb[i];
    else if (i<4608) k[t*512+i-4096]+=kb[i-4096];
    else v[t*512+i-4608]+=vb[i-4608];
}

kernel void out_batch(device const ushort *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],device const float *bias [[buffer(3)]],
    device const float *skip [[buffer(4)]],constant uint &live [[buffer(11), function(variableRows)]],
    uint3 gid [[thread_position_in_grid]],uint3 grid [[threads_per_grid]]) {
    uint inputs=variableRows ? live : batchWidth;
#ifdef CFLLM_SPLIT_BIAS
    uint64_t args[]={uint64_t(x),uint64_t(w),uint64_t(y),2880,4096,inputs};
    cf_batch(args,gid.x+gid.y*2880*8,grid.y*2880*8,128,32);
#else
    uint64_t args[]={uint64_t(x),uint64_t(w),uint64_t(bias),uint64_t(skip),
        uint64_t(y),2880,4096,inputs};
    cf_residual(args,gid.x+gid.y*2880*8,grid.y*2880*8,128,32);
#endif
}

kernel void out_bias(device float *y [[buffer(2)]],device const float *bias [[buffer(3)]],
    device const float *skip [[buffer(4)]],uint3 gid [[thread_position_in_grid]]) {
    uint i=gid.y*2880+gid.x;
    y[i]=(y[i]+bias[gid.x])+skip[i];
}

// Four vocabulary rows per SIMD group, with fixed GPT-OSS dimensions.
kernel void vocab(device const ushort *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],uint3 gid [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
    uint2 tile=tile_position(gid,grid);
    uint64_t args[]={uint64_t(x+tile.y*2880),uint64_t(w),uint64_t(out+tile.y*201088),201088,2880};
    cf_vocab(args,tile.x,201088*8,128,32);
}

// Share weights and activations across a batch without a scatter pass.
kernel void vocab_batch(device const ushort *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],uint tid [[thread_position_in_grid]]) {
    uint64_t args[]={uint64_t(x),uint64_t(w),uint64_t(out),201088,2880,batchWidth};
    cf_batch(args,tid,201088*8,128,32);
}

// Keep weights in place. Each group projects four-row tiles from a single
// selected page. Sorted source indices make the offset nonnegative.
kernel void vocab_pages(device const ushort *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],device const uint *pages [[buffer(3)]],
    uint tid [[thread_position_in_grid]],uint threads [[threads_per_grid]]) {
    uint page=tid/(128*8);
    uint offset=(pages[page]-page)*128*2880;
    uint64_t args[]={uint64_t(x),uint64_t(w+offset),uint64_t(out),threads/8,2880,batchWidth};
    cf_batch(args,tid,threads,128,32);
}

// Reference for testing the token-major Chapel projection. The vocabulary
// weights are read once per tile instead of once per predicted token.
kernel void head4(device const ushort *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],uint tid [[thread_position_in_grid]]) {
    uint row=tid/32;
    uint64_t args[]={uint64_t(w+row*2880),uint64_t(x),uint64_t(out+row*4),4,2880};
    cf_head(args,tid%32,32,32,32);
}

// One winner per 128 logits. Break ties in favor of the lowest token ID.
kernel void winners(device const float *logits [[buffer(0)]],device uint *ids [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]],uint3 grid [[threads_per_grid]]) {
    uint tid=gid.x;
    logits+=gid.y*grid.x*4; ids+=gid.y*(grid.x/32);
    uint lane=tid%32, start=(tid/32)*128;
    uint best=start+lane;
    float high=logits[best];
    for (uint j=32;j<128;j+=32) {
        uint i=start+j+lane;
        float value=logits[i];
        if (value>high) { high=value; best=i; }
    }
    float top=simd_max(high);
    uint token=simd_min(high==top ? best : 0xffffffffu);
    if (!lane) ids[tid/32]=token;
}

// 64 query heads share eight KV heads. Cache rotated keys and plain values.
kernel void rope(device float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],device float *keys [[buffer(3)]],
    device float *values [[buffer(4)]],constant uint2 &position [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint tid=gid.x, t=gid.y;
    q+=t*4096; k+=t*512; v+=t*512;
    keys+=t*512; values+=t*512;
    uint head=tid/32, j=tid%32;
    uint a=(head%64)*64+j, b=a+32;
    float x=head<64 ? q[a] : k[a], y=head<64 ? q[b] : k[b];
    float ramp=clamp((float(j)-8)/10,0.f,1.f);
    float theta=(position.x+t)*pow(150000.f,-float(j)/32)*mix(1.f,1.f/32,ramp);
    float c=cos(theta)*1.34657359f, s=sin(theta)*1.34657359f;
    if (head<64) { q[a]=c*x-s*y; q[b]=s*x+c*y; }
    else {
        keys[position.y*512+a]=c*x-s*y;
        keys[position.y*512+b]=s*x+c*y;
        values[position.y*512+a]=v[a];
        values[position.y*512+b]=v[b];
    }
}

// Eight adjacent query heads use the same KV head. N divides eight, so
// the group shares key and value loads without crossing a KV boundary.
template<uint N,bool window>
kernel void attention_heads(device const float *q [[buffer(0)]],device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]],device const float *sinks [[buffer(3)]],
    device float *out [[buffer(4)]],constant uint &firstCount [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    uint part=gid.x*N, count=firstCount+gid.y;
    // Preserve the 128-slot reduction order. Slots past the current
    // write index belong to the previous bank, even during verification.
    uint bank=((count-1)&128), last=(count-1)&127;
    if (window) count=128;
    uint chunks=window ? 1 : (firstCount+127)/128;
    q+=gid.y*4096;
    out+=gid.y*(chunks==1 ? 4096 : chunks*64*66);
    uint chunk=part/64, h=part%64, lane=tid%32, group=tid/32;
    uint start=chunk*128, n=min(count-start,128u);
    uint base=start*512+(h/8)*64;
    threadgroup float weights[128][N], peaks[4][N], sums[4][N], other[64][N];
    float score[N]={}, peak[N], result[N]={};
    if (tid<n) {
        device const float4 *query=(device const float4 *)(q+h*64);
        uint slot=window ? tid+(bank^(tid>last ? 128u : 0u)) : tid;
        device const float4 *key=(device const float4 *)(keys+base+slot*512);
        for (uint j=0;j<16;j++) {
            float4 k=key[j];
            #pragma unroll
            for (uint r=0;r<N;r++) score[r]+=dot(query[r*16+j],k);
        }
    }
    #pragma unroll
    for (uint r=0;r<N;r++) {
        score[r]=tid<n ? score[r]*.125f : -INFINITY;
        float high=simd_max(score[r]);
        if (!lane) peaks[group][r]=high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r=0;r<N;r++) {
        peak[r]=max(max(peaks[0][r],peaks[1][r]),max(peaks[2][r],peaks[3][r]));
        if (!chunk) peak[r]=max(peak[r],sinks[h+r]);
        float weight=tid<n ? exp(score[r]-peak[r]) : 0;
        weights[tid][r]=weight;
        float mass=simd_sum(weight);
        if (!lane) sums[group][r]=mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col=tid%64;
    #pragma unroll 8
    for (uint j=tid/64;j<n;j+=2) {
        uint slot=window ? j+(bank^(j>last ? 128u : 0u)) : j;
        float value=values[base+slot*512+col];
        #pragma unroll
        for (uint r=0;r<N;r++) result[r]+=weights[j][r]*value;
    }
    if (tid>=64) {
        #pragma unroll
        for (uint r=0;r<N;r++) other[col][r]=result[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<64) {
        #pragma unroll
        for (uint r=0;r<N;r++) {
            float sum=sums[0][r]+sums[1][r]+sums[2][r]+sums[3][r];
            if (!chunk) sum+=exp(sinks[h+r]-peak[r]);
            result[r]+=other[col][r];
            if (count<=128) out[(h+r)*64+col]=result[r]/sum;
            else {
                uint offset=(part+r)*66;
                out[offset+col]=result[r];
                if (!tid) { out[offset+64]=peak[r]; out[offset+65]=sum; }
            }
        }
    }
}

#define ATTENTION_KERNEL(N, WINDOW, NAME) \
    template [[host_name(NAME)]] kernel void attention_heads<N,WINDOW>(device const float *, \
        device const float *,device const float *,device const float *,device float *, \
        constant uint &,uint,uint3)
ATTENTION_KERNEL(1,false,"attention");
ATTENTION_KERNEL(2,false,"attention2");
ATTENTION_KERNEL(8,false,"attention8");
ATTENTION_KERNEL(1,true,"window_attention");
#undef ATTENTION_KERNEL

kernel void merge_attention(device const float *parts [[buffer(0)]],device float *out [[buffer(1)]],
    constant uint &chunks [[buffer(2)]],uint3 gid [[thread_position_in_grid]]) {
    parts+=gid.y*chunks*64*66; out+=gid.y*4096;
    uint h=gid.x/32,lane=gid.x%32;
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
