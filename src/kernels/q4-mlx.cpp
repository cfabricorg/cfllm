// MLX Metal projections over read-only GGUF mappings. No model conversion.
#include "q4-mlx.h"
#include "ggml.h"
#include "cuda/attention.h"
#include <memory>
#include <optional>
#include <mlx/fast.h>
#include <mlx/compile.h>
#include <algorithm>
#include <mlx/ops.h>
#include <mlx/transforms.h>
#include <mlx/backend/metal/metal.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <unistd.h>

namespace {
namespace mx=mlx::core;
using mx::array;
using Clock=std::chrono::steady_clock;
std::mutex queue_lock;
using Key=std::pair<uintptr_t,int>;
std::map<Key,array> buffers;
bool profile;
struct AttentionShape { int heads=2,span=32; };
AttentionShape decode_shape,prefill_shape;

bool read_shape(const char *name,AttentionShape& shape) {
    const char *value=getenv(name);
    if (!value) return true;
    for (int heads:{1,2,4}) for (int span:{16,32,64}) {
        if (std::to_string(heads)+"x"+std::to_string(span)==value) {
            shape={heads,span};
            return true;
        }
    }
    fprintf(stderr,"%s expects HEADSxSPAN (1,2,4 heads and 16,32,64 positions)\n",name);
    return false;
}
struct Stats {
    long calls=0,rows=0;
    double ms=0;
    void add(Clock::time_point start,int n) {
        if (!profile) return;
        ++calls;
        rows+=n;
        ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
} dense_stats,moe_stats,head_stats,mix_stats,ffn_stats,block_stats;

void report() {
    auto show=[](const char *name,const Stats &s) {
        if (s.calls) fprintf(stderr,"MLX %s: %ld evals, %ld rows, %.3f ms total, %.1f us/eval\n",
                             name,s.calls,s.rows,s.ms,1000*s.ms/s.calls);
    };
    show("chained blocks",block_stats);
    show("mixers + attention inputs",mix_stats);
    show("mixer + shared and routed experts",ffn_stats);
    show("projections",dense_stats);
    show("routed experts",moe_stats);
    show("output head and attached layers",head_stats);
}

// Metal no-copy buffers require page-aligned addresses and lengths. Keep
// the small byte offset in the shader, including for slices of fused weights.
const array& buffer(const Q4Matrix& m,int& offset) {
    static const uintptr_t mask=getpagesize()-1;
    auto ptr=reinterpret_cast<uintptr_t>(m.data);
    offset=ptr&mask;
    auto base=ptr-offset;
    size_t bytes=gg_row_bytes(m.type,m.cols)*m.rows*m.banks;
    size_t length=(bytes+offset+mask)&~mask;
    if (!bytes || length>INT32_MAX) throw std::runtime_error("invalid matrix length");
    Key key{base,int(length)};
    auto it=buffers.find(key);
    if (it!=buffers.end()) return it->second;
    void *p=reinterpret_cast<void *>(base);
    array a(p,{int(length)},mx::uint8,[](void*){});
    if (a.data<unsigned char>()!=p) throw std::runtime_error("MLX could not map GGUF without copying");
    return buffers.emplace(key,std::move(a)).first->second;
}

const char *helpers=R"MSL(
inline float q4_half(const device uchar *p) {
    return float(as_type<half>(ushort(p[0] | (ushort(p[1]) << 8))));
}
inline float q4_value(const device uchar *p, uint j, int fmt) {
    if (fmt==30) return as_type<float>((uint(p[2*j])<<16) | (uint(p[2*j+1])<<24));
    if (fmt==1) return q4_half(p+2*j);
    if (fmt==0) return as_type<float>(uint(p[4*j]) | (uint(p[4*j+1])<<8) |
                           (uint(p[4*j+2])<<16) | (uint(p[4*j+3])<<24));
    uint g=j/32, i=j%32;
    if (fmt==11) {
        uint s=j/16;
        uint lo=(p[96+s%8]>>(4*(s/8)))&15;
        uint hi=(p[104+s%4]>>(2*(s/4)))&3;
        int q=int((p[32+32*(g/4)+i]>>(2*(g%4)))&3)-((p[i]&(1u<<g)) ? 0 : 4);
        return q4_half(p+108)*float(int(lo+16*hi)-32)*float(q);
    }
    const device uchar *s=p+4;
    uint a=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
    uint b=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
    uint q=(p[(fmt==13 ? 48 : 16)+32*(g/2)+i]>>(4*(g%2)))&15;
    if (fmt==13) q|=((p[16+i]>>g)&1)<<4;
    return q4_half(p)*float(a)*float(q)-q4_half(p+2)*float(b);
}
)MSL";

// Each SIMD group owns one output row. The same kernel selects experts by
// bank index for gate/up and down, without gathering or copying matrices.
const char *swiglu=R"MSL(
#define CFABRIC_MLX
#define CFABRIC_MLX_THREAD_ARGS
)MSL"
#include "mlx-swiglu.inc"
;

const std::string dot_loop=R"MSL(
    uint lane=thread_position_in_grid.x%32;
    uint t=thread_position_in_grid.y*TILE;
    int id=routes[t];
    float acc[TILE]={};
    if (id>=0) {
        const device uchar *w=weights+(uint(id)*params[1]+r)*params[2];
        uint cols=params[4], start=(t/uint(params[3]))*cols;
        // Share four widened weights across the batch. Keep the scalar
        // reduction order for decode and handle unaligned slices below.
        if (TILE>1 && (FMT==30 || FMT==1) && cols%4==0 && params[0]%2==0) {
            for (uint j=4*lane;j<cols;j+=128) {
                ushort4 bits=*reinterpret_cast<const device packed_ushort4 *>(w+2*j);
                float4 v=FMT==30 ? as_type<float4>(uint4(bits)<<16) : float4(as_type<half4>(bits));
                for (uint b=0;b<TILE;b++) {
                    uint i=start+b*cols+j;
                    acc[b]+=dot(v,*reinterpret_cast<const device float4 *>(x+i));
                }
            }
        } else if (FMT==8) {
            // Eight lanes share a scale. Four adjacent signed bytes per lane.
            for (uint j=4*lane;j<cols;j+=128) {
                const device uchar *p=w+34*(j/32);
                float4 v=float4(*reinterpret_cast<const device packed_char4 *>(p+2+j%32))*q4_half(p);
                for (uint b=0;b<TILE;b++) {
                    uint i=start+b*cols+j;
                    acc[b]+=dot(v,*reinterpret_cast<const device float4 *>(x+i));
                }
            }
        } else if (FMT==11 && VEC3) {
            // The scalar loop is faster for a single dense four-token tile.
            // Four groups share each low-bit plane. Each lane decodes
            // the same four columns in both halves of a 256-code block.
            uint i=4*(lane%8), k=lane/8;
            for (uint j=0;j<cols;j+=256) {
                const device uchar *p=w+(j/256)*BYTES;
                uint4 signs=uint4(*reinterpret_cast<const device packed_uchar4 *>(p+i))>>k;
                uint s=2*k+i/16;
                uint scales=p[96+s], high=p[104+s%4]>>(2*(s/4));
                float d=q4_half(p+108);
                for (uint h=0;h<2;h++) {
                    uint4 low=uint4(*reinterpret_cast<const device packed_uchar4 *>(p+32+32*h+i));
                    int4 q=int4((low>>(2*k))&3u)+int4((signs>>(4*h))&1u)*4-4;
                    int scale=int(((scales>>(4*h))&15u)|(((high>>(4*h))&3u)<<4))-32;
                    float4 v=float4(q)*(d*scale);
                    for (uint b=0;b<TILE;b++) {
                        uint at=start+b*cols+j+128*h+32*k+i;
                        acc[b]+=dot(v,*reinterpret_cast<const device float4 *>(x+at));
                    }
                }
            }
        } else if (FMT==23 || FMT==20) {
            // One lane shares a scale and four packed bytes between
            // the two 16-column halves of a nonlinear group.
            constexpr int levels[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            uint i=4*(lane%4), g=lane/4;
            for (uint j=32*g;j<cols;j+=256) {
                const device uchar *p=w+(j/BLOCK)*BYTES;
                float d=q4_half(p);
                if (FMT==23) {
                    uint lo=(p[4+g/2]>>(4*(g%2)))&15;
                    uint hi=(p[2+g/4]>>(2*(g%4)))&3;
                    d*=float(int(lo+16*hi)-32);
                }
                const device uchar *codes=p+(FMT==23 ? 8+16*g : 2)+i;
                uint4 pair=uint4(*reinterpret_cast<const device packed_uchar4 *>(codes));
                for (uint h=0;h<2;h++) {
                    uint4 q=(pair>>(4*h))&15u;
                    float4 v=float4(levels[q.x],levels[q.y],levels[q.z],levels[q.w])*d;
                    for (uint b=0;b<TILE;b++) {
                        uint at=start+b*cols+j+16*h+i;
                        acc[b]+=dot(v,*reinterpret_cast<const device float4 *>(x+at));
                    }
                }
            }
        } else if (FMT==14) {
            // One SIMD group consumes a Q6_K block. The two planes
            // share high bits and each lane reads four adjacent codes.
            uint i=4*(lane%8), k=(lane/8)%2, halfBlock=lane/16;
            for (uint j=0;j<cols;j+=256) {
                const device uchar *p=w+(j/256)*BYTES;
                uint4 pair=uint4(*reinterpret_cast<const device packed_uchar4 *>(p+64*halfBlock+32*k+i));
                uint4 high=uint4(*reinterpret_cast<const device packed_uchar4 *>(p+128+32*halfBlock+i))>>(2*k);
                float d=q4_half(p+208);
                for (uint h=0;h<2;h++) {
                    uint col=128*halfBlock+32*k+i+64*h;
                    uint4 q=((pair>>(4*h))&15u)|(((high>>(4*h))&3u)<<4);
                    float4 v=float4(int4(q)-32)*(d*float(as_type<char>(p[192+col/16])));
                    for (uint b=0;b<TILE;b++) {
                        uint at=start+b*cols+j+col;
                        acc[b]+=dot(v,*reinterpret_cast<const device float4 *>(x+at));
                    }
                }
            }
        } else if (FMT==12 || FMT==13) {
            // Eight lanes read one 32-byte plane. Its two nibbles hold
            // consecutive groups of 32 values with separate scale/min.
            uint g=2*(lane/8),i=4*(lane%8);
            for (uint j=0;j<cols;j+=256) {
                const device uchar *p=w+(j/256)*BYTES;
                const device uchar *s=p+4;
                const device uchar *lo=p+(FMT==13 ? 48 : 16)+16*g+i;
                uint4 pair=uint4(*reinterpret_cast<const device packed_uchar4 *>(lo));
                uint4 high=0;
                if (FMT==13) high=uint4(*reinterpret_cast<const device packed_uchar4 *>(p+16+i))>>g;
                float d=q4_half(p),m=q4_half(p+2);
                for (uint h=0;h<2;h++) {
                    uint k=g+h;
                    uint a=k<4 ? s[k]&63 : (s[k+4]&15)|((s[k-4]>>6)<<4);
                    uint z=k<4 ? s[k+4]&63 : (s[k+4]>>4)|((s[k]>>6)<<4);
                    uint4 q=((pair>>(4*h))&15u)|(((high>>h)&1u)<<4);
                    float4 v=float4(q)*(d*a)-m*z;
                    for (uint b=0;b<TILE;b++) {
                        uint at=start+b*cols+j+32*k+i;
                        acc[b]+=dot(v,*reinterpret_cast<const device float4 *>(x+at));
                    }
                }
            }
        } else {
            for (uint j=lane;j<cols;j+=32) {
                float v=q4_value(w+(j/BLOCK)*BYTES,j%BLOCK,FMT);
                for (uint b=0;b<TILE;b++) acc[b]=fma(v,x[start+b*cols+j],acc[b]);
            }
        }
    }
)MSL";

const std::string body=R"MSL(
    uint r=thread_position_in_grid.x/32;
    const device uchar *weights=packed+params[0];
)MSL"+dot_loop+R"MSL(
    for (uint b=0;b<TILE;b++) {
        float result=simd_sum(acc[b]);
        if (lane==0) y[(t+b)*params[1]+r]=result;
    }
)MSL";

// Adjacent SIMD groups evaluate the same row of gate and up without
// materializing either projection. Two row pairs per threadgroup.
const std::string pair_body=R"MSL(
    uint r=thread_position_in_grid.x/64;
    uint side=(thread_position_in_grid.x/32)%2;
    const device uchar *weights=side ? other+params[5] : packed+params[0];
)MSL"+dot_loop+R"MSL(
    threadgroup float partial[4];
    uint slot=(r%2)*2;
    float sum=simd_sum(acc[0]);
    if (!lane) partial[slot+side]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!side && !lane) {
        float a=partial[slot],b=partial[slot+1],result;
        uint64_t args[]={uint64_t(&a),uint64_t(&b),uint64_t(&result),1};
        cf_mlx_0(args,0,1);
        y[t*params[1]+r]=result;
    }
)MSL";

array matvec(const Q4Matrix& m,const array& x,const array& routes,int n,int repeat,
             const Q4Matrix *up=nullptr) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_dot",{"packed","x","routes","params"},
                                             {"y"},body,helpers);
    static auto paired=mx::fast::metal_kernel("cf_q4_pair",{"packed","x","routes","params","other"},
                                             {"y"},pair_body,std::string(helpers)+swiglu);
    int block=32;
    switch (m.type) {
    case GG_Q3_K: case GG_Q4_K: case GG_Q5_K: case GG_Q6_K: case GG_IQ4_XS: block=256; break;
    case GG_Q8_0: case GG_IQ4_NL: case GG_F16: case GG_BF16: case GG_F32: break;
    default: throw std::runtime_error("unsupported GGML type for MLX");
    }
    int offset;
    const auto& w=buffer(m,offset);
    int extra=0;
    const auto& other=up ? buffer(*up,extra) : w;
    array params({offset,m.rows,int(gg_row_bytes(m.type,m.cols)),repeat,m.cols,extra},mx::int32);
    // Cache the traced graph, passing the weight buffer and byte offset
    // as inputs so all layers of one shape reuse the same compiled kernel.
    using Fn=std::function<std::vector<array>(const std::vector<array>&)>;
    static std::map<std::tuple<int,int,int,int>,Fn> compiled;
    // Reuse each decoded weight across partial dense batches. Q8 has
    // cheaper unpacking and benefits from more independent SIMD groups.
    int tile=1;
    if (m.banks==1 && repeat==1) {
        if (n==8) tile=m.type==GG_Q8_0 ? 8 : 4;
        else if (m.type==GG_Q8_0) tile=n==4 ? 4 : n%2==0 ? 2 : 1;
        else if (n==6 && (m.type==GG_Q3_K || m.type==GG_Q6_K)) tile=2;
        else tile=n;
    }
    auto& run=compiled[{m.type,m.rows,n,up ? -1 : tile}];
    if (!run) {
        int type=m.type,rows=m.rows;
        bool pair=up!=nullptr;
        run=mx::compile(Fn([=](const std::vector<array>& args) {
            return (pair ? paired : kernel)(args,{{n,rows}},{mx::float32},{rows*(pair ? 64 : 32),n/tile,1},{128,1,1},
                          {{"TILE",tile},{"VEC3",type==GG_Q3_K && (n!=4 || tile==1)},{"BLOCK",block},{"BYTES",int(gg_row_bytes(type,block))},{"FMT",type}},
                          std::nullopt,false,mx::Device::gpu);
        }));
    }
    if (up) return run({w,x,routes,params,other})[0];
    return run({w,x,routes,params})[0];
}

int project(const Q4Matrix *m,int count,const float *x,int n,float **out) try {
    std::lock_guard lock(queue_lock);
    auto start=profile ? Clock::now() : Clock::time_point{};
    array input(x,{n,m->cols},mx::float32);
    int ids[8]={};
    array routes(ids,{n},mx::int32);
    std::vector<array> ys;
    for (int i=0;i<count;i++) ys.push_back(matvec(m[i],input,routes,n,1));
    mx::eval(ys);
    for (int i=0;i<count;i++) memcpy(out[i],ys[i].data<float>(),n*m[i].rows*sizeof(float));
    (m->rows>65536 ? head_stats : dense_stats).add(start,n);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX projection: %s\n",e.what());
    return 1;
}

array feed(const Q4Matrix *m,const array& input,const array& routes,int n,int k) {
    // Wider tiles already saturate the GPU on M1 Max.
    if (n==1 && m[0].banks>1 && m[0].type==m[1].type && m[0].banks==m[1].banks &&
        m[0].cols==m[1].cols && m[0].rows==m[1].rows && m[0].rows%2==0) {
        auto hidden=matvec(m[0],input,routes,n*k,k,m+1);
        return matvec(m[2],hidden,routes,n*k,1);
    }
    auto gate=matvec(m[0],input,routes,n*k,k);
    auto up=matvec(m[1],input,routes,n*k,k);
    auto hidden=mx::multiply(mx::multiply(gate,mx::sigmoid(gate)),up);
    return matvec(m[2],hidden,routes,n*k,1);
}

// Keep each 256-way router row in one SIMD group. Only the eight
// winners need softmax. Equal scores choose the smaller expert ID.
static std::vector<array> top8(const array& scores,int n) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_top8",{"scores"},{"ids","mass"},R"MSL(
        uint t=thread_position_in_grid.x/32,lane=thread_position_in_grid.x%32;
        float v[8];
        for (uint j=0;j<8;j++) v[j]=scores[t*256+j*32+lane];
        float peak=0.f,sum=0.f,weight=0.f;
        for (uint k=0;k<8;k++) {
            float best=v[0];
            uint id=lane;
            for (uint j=1;j<8;j++) {
                if (v[j]>best) { best=v[j]; id=32*j+lane; }
            }
            float high=simd_max(best);
            uint winner=simd_min(best==high ? id : 256u);
            for (uint j=0;j<8;j++) if (j*32+lane==winner) v[j]=-INFINITY;
            if (!k) peak=high;
            float w=exp(high-peak);
            if (lane==k) { ids[t*8+k]=int(winner); weight=w; }
            sum+=w;
        }
        if (lane<8) mass[t*8+lane]=weight/sum;
    )MSL");
    return kernel({scores},{{n*8},{n,8}},{mx::int32,mx::float32},
                  {n*32,1,1},{32,1,1},{},std::nullopt,false,mx::Device::gpu);
}

static array stream_mix(const array& xn,const array& up,int n) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_streams",{"xn","up"},{"mixed"},R"MSL(
        uint i=thread_position_in_grid.x;
        uint j=(i/2048)*8192+i%2048;
        float v=0;
        for (uint h=0;h<4;h++,j+=2048) v+=xn[j]/(1.f+exp(-up[j]));
        mixed[i]=.25f*v;
    )MSL");
    return kernel({xn,up},{{n,2048}},{mx::float32},{n*2048,1,1},{256,1,1},
                  {},std::nullopt,false,mx::Device::gpu)[0];
}

static array combine(const array& expert,const array& mass,const array& shared,const array& gate,int n) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_combine",{"expert","mass","common","gate"},
        {"result"},R"MSL(
        uint i=thread_position_in_grid.x,t=i/2048;
        float v=0.f;
        for (uint k=0;k<8;k++) v=fma(mass[t*8+k],expert[(t*8+k)*2048+i%2048],v);
        result[i]=v+common[i]/(1.f+exp(-gate[t]));
    )MSL");
    return kernel({expert,mass,shared,gate},{{n,2048}},{mx::float32},{n*2048,1,1},{256,1,1},
                  {},std::nullopt,false,mx::Device::gpu)[0];
}

static std::pair<array,array> mixer(const Q4Matrix *hc,const Q4FeedForward *ffn,
                                    const array& xn,const array& routes,int n) {
    auto down=matvec(hc[0],xn,routes,n,1);
    auto inject=hc[0].rows==260 ? mx::slice(down,{0,256},{n,260}) : down;
    auto low=mx::multiply(mx::slice(down,{0,0},{n,256}),array(0.25f));
    auto up=matvec(hc[1],mx::multiply(low,mx::sigmoid(low)),routes,n,1);
    auto y=stream_mix(xn,up,n);
    if (ffn) {
        auto scores=matvec(ffn->router,y,routes,n,1);
        auto selected=top8(scores,n);
        auto expert=feed(ffn->experts,y,selected[0],n,8);
        auto shared=feed(ffn->shared,y,routes,n,1);
        auto gate=matvec(ffn->shared_gate,y,routes,n,1);
        y=combine(expert,selected[1],shared,gate,n);
    }
    return {y,inject};
}

// Keep HC down/injection, SiLU, HC up, stream gating and optionally the
// complete MoE in one graph. The CPU needs only the residual and four scales.
int mix(const Q4Matrix *hc,const Q4FeedForward *ffn,const float *normalized,
        int n,float *out,float *injection,const Q4Matrix *next,int count,float **projected) try {
    std::lock_guard lock(queue_lock);
    auto start=profile ? Clock::now() : Clock::time_point{};
    int zero[8]={};
    array routes(zero,{n},mx::int32);
    array xn(normalized,{n,8192},mx::float32);
    auto [y,inject]=mixer(hc,ffn,xn,routes,n);
    std::vector<array> outputs={y,inject};
    for (int i=0;i<count;i++) outputs.push_back(matvec(next[i],y,routes,n,1));
    mx::eval(outputs);
    for (int i=0;i<count;i++)
        memcpy(projected[i],outputs[i+2].data<float>(),n*next[i].rows*sizeof(float));
    memcpy(out,y.data<float>(),n*2048*sizeof(float));
    for (int i=0;i<n;i++) memcpy(injection+4*i,inject.data<float>()+i*inject.strides()[0],4*sizeof(float));
    (ffn ? ffn_stats : mix_stats).add(start,n);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX mixer: %s\n",e.what());
    return 1;
}

// Update the four residual streams and normalize each 2048-wide row.
// One threadgroup owns a row, so the normalized input never visits the CPU.
static std::vector<array> residual(const array& x,const array& y,const array& inject,
                                   const unsigned short *norm,int n) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_residual",{"x","y","inject","gamma"},
        {"updated","normalized"},R"MSL(
        uint row=thread_position_in_grid.x/256, i=thread_position_in_grid.x%256;
        float gain=2.f/(1.f+exp(-.25f*inject[row]));
        float v[8],ss=0;
        for (uint j=0;j<8;j++) {
            uint k=i+256*j;
            uint pos=row*2048+k;
            v[j]=fma(gain,y[(row/4)*2048+k],x[pos]);
            updated[pos]=v[j];
            ss=fma(v[j],v[j],ss);
        }
        threadgroup float partial[8];
        float part=simd_sum(ss);
        if (i%32==0) partial[i/32]=part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum=simd_sum(i%32<8 ? partial[i%32] : 0.f);
        float scale=rsqrt(sum/2048.f+1e-6f);
        for (uint j=0;j<8;j++) {
            uint k=i+256*j;
            float w=as_type<float>(uint(gamma[(row%4)*2048+k])<<16);
            float z=v[j]*scale;
            normalized[row*2048+k]=fma(z,w,z);
        }
    )MSL");
    array weights(norm,{8192},mx::uint16);
    return kernel({x,y,inject,weights},{{n,8192},{n,8192}},{mx::float32,mx::float32},
                  {n*4*256,1,1},{256,1,1},{},std::nullopt,false,mx::Device::gpu);
}

// Each GGUF layer has immutable packed weights. Trace once per layer
// and tile size so that decode reuses the graph and its constant arguments.
using BlockFn=std::function<std::vector<array>(const std::vector<array>&)>;
// Only the vocabulary mixer has no four-row injection tail.
static bool output_head(const Q4MLXBlock *b) {
    return b->count==1 && b->attn[0].rows==256;
}

static std::vector<array> block_graph(const Q4MLXBlock *b,int n,bool verify,const std::vector<array>& args) {
    const auto& x=args[0];
    const auto& input=args[1];
    const auto& inject=args[2];
    int zero[8]={};
    array routes(zero,{n},mx::int32);
    auto project_inputs=[&](const array& streams,const array& normalized) {
        auto [y,gates]=mixer(b->attn,nullptr,normalized,routes,n);
        std::vector<array> outputs={streams,y,gates};
        for (int i=0;i<b->count;i++) outputs.push_back(matvec(b->next[i],y,routes,n,1));
        return outputs;
    };
    if (!b->output.data) return project_inputs(x,input);
    auto attention=matvec(b->output,input,routes,n,1);
    auto h=residual(x,attention,inject,b->ffn_norm,n);
    auto [ffn,scale]=mixer(b->ffn,b->feed,h[1],routes,n);
    if (b->attn_norm) {
        auto r=residual(h[0],ffn,scale,b->attn_norm,n);
        if (output_head(b)) {
            if (verify) {
                auto mixed=mixer(b->attn,nullptr,r[1],routes,n).first;
                return {matvec(b->next[0],mixed,routes,n,1)};
            }
            auto last=mx::slice(r[1],{n-1,0},{n,8192});
            auto mixed=mixer(b->attn,nullptr,last,routes,1).first;
            return {matvec(b->next[0],mixed,routes,1,1)};
        }
        return project_inputs(r[0],r[1]);
    } else {
        auto gain=mx::multiply(mx::sigmoid(mx::multiply(scale,array(.25f))),array(2.f));
        auto delta=mx::multiply(mx::reshape(gain,{n,4,1}),mx::reshape(ffn,{n,1,2048}));
        auto result=mx::add(h[0],mx::reshape(delta,{n,8192}));
        return {result};
    }
}

static std::vector<array> run_block(const Q4MLXBlock *b,int n,const array& x,
                                    const array& input,const array& inject,bool verify=false) {
    // A replacement output head can share the layer's other weights.
    // Bind its mapping and width to the trace used by the winner reduction.
    static std::map<std::tuple<const void *,const void *,int,int,const void *,int,bool>,BlockFn> compiled;
    const auto *head=output_head(b) ? &b->next[0] : nullptr;
    auto& run=compiled[{b->feed,b->output.data,n,b->count,head ? head->data : nullptr,
                        head ? head->rows : 0,verify}];
    if (!run) {
        run=mx::compile(BlockFn([block=*b,n,verify](const std::vector<array>& args) {
            return block_graph(&block,n,verify,args);
        }));
    }
    return run({x,input,inject});
}

// Inputs are the 4 attention projections, followed by convolution history
// and recurrent matrices. Keep the token loop causal within each tile.
static std::vector<array> delta_graph(const Q4MLXDelta& d,int n,const std::vector<array>& args) {
    static auto conv=mx::fast::metal_kernel("cf_q4_conv",{"qkv","filter","history"},
        {"packed","next_history"},R"MSL(
        uint j=thread_position_in_grid.x;
        float3 h=float3(history[3*j],history[3*j+1],history[3*j+2]);
        float4 w=as_type<float4>(uint4(*reinterpret_cast<const device ushort4 *>(filter+4*j))<<16);
        for (uint t=0;t<N;t++) {
            float u=qkv[8192*t+j];
            float a=dot(float4(h,u),w);
            packed[8192*t+j]=a/(1.f+exp(-a));
            h=float3(h.yz,u);
        }
        next_history[3*j]=h.x;
        next_history[3*j+1]=h.y;
        next_history[3*j+2]=h.z;
    )MSL");
    // Normalize Q and K once per head. The GGUF groups value heads as
    // two consecutive copies of the 16 query/key heads.
    static auto prepare=mx::fast::metal_kernel("cf_q4_prepare",{"packed","alpha","beta","dt","slope"},
        {"qk","factors"},R"MSL(
        uint i=thread_position_in_grid.x,h=i/32,t=h/32,j=h%32;
        float4 v=*reinterpret_cast<const device float4 *>(packed+8192*t+j*128+(i%32)*4);
        float ss=simd_sum(dot(v,v))+1e-6f;
        float scale=rsqrt(j<16 ? ss*128.f : ss);
        *reinterpret_cast<device float4 *>(qk+4*i)=v*scale;
        if (i%32==0) {
            float u=alpha[h]+dt[j];
            float step=max(u,0.f)+log1p(exp(-abs(u)));
            factors[2*h]=exp(slope[j]*step);
            factors[2*h+1]=1.f/(1.f+exp(-beta[h]));
        }
    )MSL");
    // One SIMD group per 128-wide state row. Four FP32 values per
    // lane stay live across all prompt tokens, with one final store.
    static auto update=mx::fast::metal_kernel("cf_q4_update",{"packed","qk","factors","memory"},
        {"raw","next_memory"},R"MSL(
        uint i=thread_position_in_grid.x,row=i/32,h=row/128;
        float4 state=*reinterpret_cast<const device float4 *>(memory+4*i);
        for (uint t=0;t<N;t++) {
            uint at=t*4096+(h%16)*128+(i%32)*4;
            float4 q=*reinterpret_cast<const device float4 *>(qk+at);
            float4 k=*reinterpret_cast<const device float4 *>(qk+at+2048);
            float2 f=*reinterpret_cast<const device float2 *>(factors+2*(t*32+h));
            float pred=simd_sum(dot(state,k));
            float delta=(packed[t*8192+4096+row]-f.x*pred)*f.y;
            state=fma(state,float4(f.x),k*delta);
            float value=simd_sum(dot(state,q));
            if (i%32==0) raw[t*4096+row]=value;
        }
        *reinterpret_cast<device float4 *>(next_memory+4*i)=state;
    )MSL");
    static auto gate=mx::fast::metal_kernel("cf_q4_delta_gate",{"raw","z","norm"},{"context"},R"MSL(
        uint i=thread_position_in_grid.x;
        float4 v=*reinterpret_cast<const device float4 *>(raw+4*i);
        float4 g=*reinterpret_cast<const device float4 *>(z+4*i);
        float4 w=*reinterpret_cast<const device float4 *>(norm+4*(i%32));
        float scale=rsqrt(simd_sum(dot(v,v))/128.f+1e-6f);
        *reinterpret_cast<device float4 *>(context+4*i)=v*scale*w/(1.f+exp(-g));
    )MSL");
    array filter(d.filter,{32768},mx::uint16),dt(d.dt,{32},mx::float32);
    array norm(d.norm,{128},mx::float32),slope(d.slope,{32},mx::float32);
    auto packed=conv({args[0],filter,args[4]},{{n,8192},{24576}},{mx::float32,mx::float32},
                     {8192,1,1},{128,1,1},{{"N",n}},std::nullopt,false,mx::Device::gpu);
    auto keys=prepare({packed[0],args[2],args[3],dt,slope},{{n,4096},{n,64}},{mx::float32,mx::float32},
                      {n*1024,1,1},{128,1,1},{},std::nullopt,false,mx::Device::gpu);
    auto state=update({packed[0],keys[0],keys[1],args[5]},{{n,4096},{524288}},{mx::float32,mx::float32},
                      {4096*32,1,1},{128,1,1},{{"N",n}},std::nullopt,false,mx::Device::gpu);
    auto y=gate({state[0],args[1],norm},{{n,4096}},{mx::float32},
                {n*1024,1,1},{128,1,1},{},std::nullopt,false,mx::Device::gpu);
    return {y[0],packed[1],state[1]};
}

struct DeltaCache {
    array history,memory;
};

// Array handles share evaluated buffers. A later update replaces only
// the active request's handles, preserving the cached prefix.
extern "C" void *q4_mlx_clone(void *cache) {
    std::lock_guard lock(queue_lock);
    return new(std::nothrow) DeltaCache(*static_cast<DeltaCache *>(cache));
}

extern "C" void q4_mlx_state(void *cache,float *history,float *memory,int release) {
    std::lock_guard lock(queue_lock);
    auto *s=static_cast<DeltaCache *>(cache);
    if (history) memcpy(history,s->history.data<float>(),24576*sizeof(float));
    if (memory) memcpy(memory,s->memory.data<float>(),524288*sizeof(float));
    if (release) delete s;
}

namespace {
// The decoder appends normalized keys and projected values directly to
// shared MLX buffers. Preserve committed rows across capacity changes.
struct AttentionCache {
    array keys,values;
    std::optional<array> pending;
    std::optional<std::pair<array,array>> residuals;
    explicit AttentionCache(int rows):
        keys(mx::allocator::malloc(size_t(rows)*512*sizeof(float)),{rows,512},mx::float32),
        values(mx::allocator::malloc(size_t(rows)*512*sizeof(float)),{rows,512},mx::float32) {}
};

// A SIMD group reduces a contiguous chunk of the vocabulary. Pass only
// the chunk winners to the host, propagating invalid logits even on a loss.
static std::vector<array> winners(const array& scores,int rows,int width) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_winners",{"scores"},{"ids","highs"},R"MSL(
        uint lane=thread_position_in_grid.x%32, chunk=thread_position_in_grid.x/32;
        uint row=thread_position_in_grid.y;
        float high=-INFINITY;
        uint best=WIDTH;
        bool bad=false;
        for (uint j=chunk*512+lane;j<min(uint(WIDTH),chunk*512+512);j+=32) {
            float v=scores[row*WIDTH+j];
            bad|=!(v>-1.e20f && v<1.e20f);
            if (v>high) { high=v; best=j; }
        }
        float peak=simd_max(high);
        uint id=simd_min(high==peak ? best : uint(WIDTH));
        bool invalid=simd_any(bad);
        if (!lane) {
            uint i=row*((WIDTH+511)/512)+chunk;
            ids[i]=invalid ? -1 : int(id);
            highs[i]=peak;
        }
    )MSL");
    int chunks=(width+511)/512;
    return kernel({scores},{{rows,chunks},{rows,chunks}},{mx::int32,mx::float32},
                  {chunks*32,rows,1},{128,1,1},{{"WIDTH",width}},std::nullopt,false,mx::Device::gpu);
}

// The last block projects the next full-attention inputs or returns
// streams to the CPU for the layer-one embedding or vocabulary head.
int run_chain(AttentionCache *kv,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,int n,
                            const float *context,float *streams,float *injection,
                            float *mixed,float **projected,int *best=nullptr,bool verify=false,
                            AttentionCache *next=nullptr) try {
    std::lock_guard lock(queue_lock);
    if (depth<0 || depth>3 || n<1 || n>8) return 1;
    auto start=profile ? Clock::now() : Clock::time_point{};
    bool first=!blocks->output.data;
    if (first && !depth) return 1;
    if (kv && (first || !kv->pending || kv->pending->shape(0)!=n)) return 1;
    bool reuse=kv && kv->residuals.has_value();
    if (reuse && kv->residuals->first.shape(0)!=n) return 1;
    array x=reuse ? std::move(kv->residuals->first) : array(streams,{n,8192},mx::float32);
    array input=kv ? std::move(*kv->pending) : array(context,{n,first ? 8192 : 4096},mx::float32);
    if (kv) kv->pending.reset();
    float zero[32]={};
    array inject=reuse ? std::move(kv->residuals->second) :
                         array(first ? zero : injection,{n,4},mx::float32);
    if (reuse) kv->residuals.reset();
    std::vector<array> states;
    for (int j=0;j<depth;j++) {
        const auto& d=delta[j];
        const auto& block=blocks[j];
        if (!d.cache || block.count!=4 || !block.attn_norm ||
            block.next[0].rows!=8192 || block.next[1].rows!=4096 ||
            block.next[2].rows!=32 || block.next[3].rows!=32) return 1;
        auto y=run_block(&block,n,x,input,inject);
        auto *cache=static_cast<DeltaCache *>(*d.cache);
        if (!cache) {
            cache=new DeltaCache{array(d.history,{24576},mx::float32),
                                 array(d.memory,{524288},mx::float32)};
            *d.cache=cache;
        }
        static std::map<std::pair<const void *,int>,BlockFn> compiled;
        auto& run=compiled[{d.filter,n}];
        if (!run) {
            Q4MLXDelta weights={d.filter,d.norm,d.dt,d.slope};
            run=mx::compile(BlockFn([weights,n](const std::vector<array>& args) {
                return delta_graph(weights,n,args);
            }));
        }
        auto result=run({y[3],y[4],y[5],y[6],cache->history,cache->memory});
        x=y[0];
        inject=y[2];
        input=result[0];
        states.push_back(result[1]);
        states.push_back(result[2]);
    }
    const Q4MLXBlock *b=blocks+depth;
    auto outputs=run_block(b,n,x,input,inject,verify);
    if (best) {
        if (!output_head(b)) return 1;
        outputs=winners(outputs[0],verify ? n : 1,b->next[0].rows);
    }
    outputs.insert(outputs.end(),states.begin(),states.end());
    mx::eval(outputs);
    for (int j=0;j<depth;j++) {
        auto *cache=static_cast<DeltaCache *>(*delta[j].cache);
        cache->history=states[2*j];
        cache->memory=states[2*j+1];
    }
    if (output_head(b)) {
        if (best) {
            auto ids=outputs[0].data<int>();
            auto highs=outputs[1].data<float>();
            int chunks=outputs[0].shape(1);
            for (int r=0;r<outputs[0].shape(0);r++) {
                int winner=r*chunks;
                for (int i=r*chunks;i<(r+1)*chunks;i++) {
                    if (ids[i]<0) return 1;
                    if (highs[i]>highs[winner]) winner=i;
                }
                best[r]=ids[winner];
            }
        } else memcpy(projected[0],outputs[0].data<float>(),b->next[0].rows*sizeof(float));
        head_stats.add(start,1);
        return 0;
    }
    if (b->attn_norm) {
        const auto& y=outputs[1];
        const auto& gates=outputs[2];
        for (int i=0;i<b->count;i++)
            memcpy(projected[i],outputs[i+3].data<float>(),n*b->next[i].rows*sizeof(float));
        if (mixed) memcpy(mixed,y.data<float>(),n*2048*sizeof(float));
        if (next) next->residuals.emplace(outputs[0],gates);
        else for (int i=0;i<n;i++)
            memcpy(injection+4*i,gates.data<float>()+i*gates.strides()[0],4*sizeof(float));
    }
    if (!next) memcpy(streams,outputs[0].data<float>(),n*8192*sizeof(float));
    block_stats.add(start,n);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX Qwen4 block: %s\n",e.what());
    return 1;
}

}

extern "C" int q4_mlx_bridge(void *src,void *dst,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,
                             int depth,int n,const float *context,float *streams,float *injection,
                             float *mixed,float **projected) {
    if (!dst || depth<0 || depth>3 || !blocks[depth].attn_norm || output_head(blocks+depth)) return 1;
    return run_chain(static_cast<AttentionCache *>(src),blocks,delta,depth,n,context,streams,
                     injection,mixed,projected,nullptr,false,static_cast<AttentionCache *>(dst));
}

extern "C" int q4_mlx_greedy(void *cache,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,
                             int n,const float *context,float *streams,float *injection,int *best) {
    if (!best) return 1;
    return run_chain(static_cast<AttentionCache *>(cache),blocks,delta,depth,n,context,
                     streams,injection,nullptr,nullptr,best);
}

extern "C" int q4_mlx_verify(void *cache,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,
                             int n,const float *context,float *streams,float *injection,int *best) {
    if (!best) return 1;
    return run_chain(static_cast<AttentionCache *>(cache),blocks,delta,depth,n,context,
                     streams,injection,nullptr,nullptr,best,true);
}

extern "C" int q4_mlx_chain(const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,int n,
                            const float *context,float *streams,float *injection,
                            float *mixed,float **projected) {
    return run_chain(nullptr,blocks,delta,depth,n,context,streams,injection,mixed,projected);
}

extern "C" int q4_mlx_attention_chain(void *cache,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,
                                      int depth,int n,float *streams,float *injection,
                                      float *mixed,float **projected) {
    if (!cache) return 1;
    return run_chain(static_cast<AttentionCache *>(cache),blocks,delta,depth,n,nullptr,
                     streams,injection,mixed,projected);
}

extern "C" int q4_mlx_block(const Q4MLXBlock *b,int n,const float *context,float *streams,
                            float *injection,float *mixed,float **projected) {
    return q4_mlx_chain(b,nullptr,0,n,context,streams,injection,mixed,projected);
}

int moe(const Q4Matrix *m,const float *x,int n,const int *ids,const int *widths,
        const float *weights,float *out) try {
    std::lock_guard lock(queue_lock);
    auto start=profile ? Clock::now() : Clock::time_point{};
    int index[64];
    float mass[64];
    int k=*std::max_element(widths,widths+n);
    for (int t=0;t<n;t++) for (int j=0;j<k;j++) {
        index[t*k+j]=j<widths[t] ? ids[8*t+j] : -1;
        mass[t*k+j]=j<widths[t] ? weights[8*t+j] : 0;
    }
    array input(x,{n,m->cols},mx::float32);
    array routes(index,{n*k},mx::int32);
    array scale(mass,{n,k,1},mx::float32);
    auto down=feed(m,input,routes,n,k);
    auto y=mx::sum(mx::multiply(mx::reshape(down,{n,k,m[2].rows}),scale),1);
    mx::eval(y);
    memcpy(out,y.data<float>(),n*m[2].rows*sizeof(float));
    moe_stats.add(start,n);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX experts: %s\n",e.what());
    return 1;
}
}

extern "C" const Q4MLX *q4_mlx_init(void) try {
    static const Q4MLX api={mix,project,moe};
    if (!mx::metal::is_available()) return nullptr;
    mx::set_default_device(mx::Device::gpu);
    if (!read_shape("CFLLM_Q4_MLX_DECODE",decode_shape) ||
        !read_shape("CFLLM_Q4_MLX_PREFILL",prefill_shape)) return nullptr;
    profile=getenv("CFLLM_Q4_MLX_PROFILE")!=nullptr;
    if (profile) std::atexit(report);
    return &api;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX initialization: %s\n",e.what());
    return nullptr;
}

namespace {
int resize_attention(void **cache,int capacity,float **keys,float **values) try {
    std::lock_guard lock(queue_lock);
    auto *old=static_cast<AttentionCache *>(*cache);
    if (!capacity) {
        delete old;
        *cache=nullptr;
        return 0;
    }
    if (capacity<0 || capacity>INT32_MAX/512) return 1;
    auto next=std::make_unique<AttentionCache>(capacity);
    float *k=next->keys.data<float>(),*v=next->values.data<float>();
    if (old) {
        size_t bytes=size_t(std::min(capacity,old->keys.shape(0)))*512*sizeof(float);
        memcpy(k,old->keys.data<float>(),bytes);
        memcpy(v,old->values.data<float>(),bytes);
    }
    *keys=k;
    *values=v;
    *cache=next.release();
    delete old;
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX KV storage: %s\n",e.what());
    return 1;
}

const char *attention_gate=R"MSL(
#define CFABRIC_MLX
#define CFABRIC_MLX_THREAD_ARGS
)MSL"
#include "mlx-gate.inc"
;

int run_attention(void *cache,int pos,int n,const float *queries,const int *selected,float *out) try {
    std::lock_guard lock(queue_lock);
    auto *kv=static_cast<AttentionCache *>(cache);
    if (!kv || n<1 || n>8 || pos<0 || pos>kv->keys.shape(0)-n) return 1;
    // Dense rows within a tile crossing the search boundary have only
    // a count. Avoid reading their uninitialized index slots.
    int lists[8*ATTENTION_STRIDE];
    int stride=selected ? ATTENTION_STRIDE : 1;
    if (selected) std::fill_n(lists,n*stride,0);
    int longest=0;
    for (int t=0;t<n;t++) {
        int end=pos+t+1;
        int count=selected ? selected[t*ATTENTION_STRIDE] : end;
        if (count<=0 || count>=ATTENTION_STRIDE || count>end) return 1;
        int *list=lists+t*stride;
        list[0]=count;
        if (!selected) {
            longest=end;
            continue;
        }
        if (count==end) {
            for (int i=0;i<count;i++) list[i+1]=i;
        } else {
            for (int i=1;i<=count;i++) {
                int row=selected[t*ATTENTION_STRIDE+i];
                if (row<0 || row>=end) return 1;
                list[i]=row;
            }
        }
        longest=std::max(longest,count);
    }
    // Each SIMD group owns two adjacent query heads in the same KV
    // group. Share both float4 loads while keeping separate softmax sums.
    static auto split=mx::fast::metal_kernel("cf_q4_attend",{"query","keys","values","lists"},
        {"partial"},R"MSL(
        uint i=thread_position_in_grid.x, lane=i%32, head=(i/32)*HEADS;
        uint part=thread_position_in_grid.y, t=thread_position_in_grid.z;
        auto list=lists+t*STRIDE;
        uint lo=part*SPAN,hi=min(lo+uint(SPAN),uint(list[0]));
        uint col=lane*4, base=(t*16+head)*512+col;
        float4 qa[HEADS],qb[HEADS],a[HEADS]={},b[HEADS]={};
        float peak[HEADS],mass[HEADS]={};
        for (uint h=0;h<HEADS;h++) {
            qa[h]=*reinterpret_cast<const device float4 *>(query+base+h*512);
            qb[h]=*reinterpret_cast<const device float4 *>(query+base+h*512+128);
            peak[h]=-INFINITY;
        }
        for (uint j=lo;j<hi;j++) {
            uint row=STRIDE==1 ? j : uint(list[1+j]);
            uint at=row*512+(head/8)*256+col;
            float4 ka=*reinterpret_cast<const device float4 *>(keys+at);
            float4 kb=*reinterpret_cast<const device float4 *>(keys+at+128);
            float4 va=*reinterpret_cast<const device float4 *>(values+at);
            float4 vb=*reinterpret_cast<const device float4 *>(values+at+128);
            for (uint h=0;h<HEADS;h++) {
                float score=simd_sum(dot(qa[h],ka)+dot(qb[h],kb))*.0625f;
                float next=max(peak[h],score);
                float old=exp(peak[h]-next),w=exp(score-next);
                a[h]=fma(a[h],float4(old),w*va);
                b[h]=fma(b[h],float4(old),w*vb);
                mass[h]=mass[h]*old+w;
                peak[h]=next;
            }
        }
        for (uint h=0;h<HEADS;h++) {
            uint dst=((t*16+head+h)*threads_per_grid.y+part)*264;
            *reinterpret_cast<device float4 *>(partial+dst+col)=a[h];
            *reinterpret_cast<device float4 *>(partial+dst+128+col)=b[h];
            if (!lane) { partial[dst+256]=peak[h]; partial[dst+257]=mass[h]; }
        }
    )MSL");
    static auto merge=mx::fast::metal_kernel("cf_q4_merge",{"query","partial","parts"},
        {"result"},R"MSL(
        uint i=thread_position_in_grid.x, h=i/32, col=(i%32)*4;
        const device float *p=partial+h*parts[0]*264;
        float peak=-INFINITY,mass=0;
        float4 a=0,b=0;
        for (int j=0;j<parts[0];j++,p+=264) {
            float next=max(peak,p[256]);
            float old=exp(peak-next),w=exp(p[256]-next);
            a=fma(a,float4(old),w*(*reinterpret_cast<const device float4 *>(p+col)));
            b=fma(b,float4(old),w*(*reinterpret_cast<const device float4 *>(p+128+col)));
            mass=mass*old+w*p[257];
            peak=next;
        }
        float4 sums[2]={a,b},gate[2],y[2];
        for (uint j=0;j<2;j++)
            gate[j]=*reinterpret_cast<const device float4 *>(query+h*512+256+col+128*j);
        uint64_t args[]={uint64_t(sums),uint64_t(gate),uint64_t(&mass),uint64_t(y),8};
        cf_mlx_0(args,0,1);
        for (uint j=0;j<2;j++)
            *reinterpret_cast<device float4 *>(result+h*256+col+128*j)=y[j];
    )MSL",attention_gate);
    auto [heads,span]=n==1 ? decode_shape : prefill_shape;
    int parts=(longest+span-1)/span;
    array q(queries,{n,8192},mx::float32),indices(lists,{n,stride},mx::int32);
    // Cache the dispatch graph across layers and requests. KV storage
    // and causal lists must stay inputs, never captured prefix constants.
    static std::map<std::tuple<int,int,int,int,int>,BlockFn> compiled;
    auto& run=compiled[{n,parts,stride,heads,span}];
    if (!run) {
        run=mx::compile(BlockFn([=](const std::vector<array>& args) {
            auto partial=split(args,{{n,16,parts,264}},{mx::float32},
                               {512/heads,parts,n},{128,1,1},
                               {{"HEADS",heads},{"SPAN",span},{"STRIDE",stride}},
                               std::nullopt,false,mx::Device::gpu);
            return merge({args[0],partial[0],array({parts},mx::int32)},{{n,4096}},{mx::float32},
                         {n*512,1,1},{128,1,1},{},std::nullopt,false,mx::Device::gpu);
        }));
    }
    auto y=run({q,kv->keys,kv->values,indices});
    if (!out) {
        // The next projection consumes the lazy array in the same eval.
        kv->pending=std::move(y[0]);
        return 0;
    }
    mx::eval(y);
    memcpy(out,y[0].data<float>(),n*4096*sizeof(float));
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX attention: %s\n",e.what());
    return 1;
}
}

extern "C" const Q4MLXAttention *q4_mlx_attention(void) {
    static const Q4MLXAttention api={resize_attention,run_attention};
    return &api;
}
