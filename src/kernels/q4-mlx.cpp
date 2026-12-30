// MLX Metal projections over read-only GGUF mappings. No model conversion.
#include "q4-mlx.h"
#include "ggml.h"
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
struct Stats {
    long calls=0,rows=0;
    double ms=0;
    void add(Clock::time_point start,int n) {
        if (!profile) return;
        ++calls;
        rows+=n;
        ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
} dense_stats,moe_stats,head_stats,mix_stats,ffn_stats;

void report() {
    auto show=[](const char *name,const Stats &s) {
        if (s.calls) fprintf(stderr,"MLX %s: %ld evals, %ld rows, %.3f ms total, %.1f us/eval\n",
                             name,s.calls,s.rows,s.ms,1000*s.ms/s.calls);
    };
    show("mixers + attention inputs",mix_stats);
    show("mixer + shared and routed experts",ffn_stats);
    show("projections",dense_stats);
    show("routed experts",moe_stats);
    show("output head",head_stats);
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
    if (fmt==14) {
        uint h=j/128, k=g%4;
        uint lo=p[h*64+(k%2)*32+i]>>((k/2)*4);
        uint hi=p[128+h*32+i]>>(2*k);
        int q=int((lo&15)|((hi&3)<<4))-32;
        return q4_half(p+208)*float(as_type<char>(p[192+j/16]))*float(q);
    }
    if (fmt==23 || fmt==20) {
        constexpr int levels[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        float d=q4_half(p);
        if (fmt==23) {
            uint lo=(p[4+g/2]>>((g%2)*4))&15;
            uint hi=(p[2+g/4]>>((g%4)*2))&3;
            d*=float(int(lo+16*hi)-32);
        }
        uint q=p[(fmt==23 ? 8 : 2)+16*g+i%16]>>((i/16)*4);
        return d*levels[q&15];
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
const char *body=R"MSL(
    uint lane=thread_position_in_grid.x%32;
    uint r=thread_position_in_grid.x/32;
    uint t=thread_position_in_grid.y*TILE;
    int id=routes[t];
    float acc[TILE]={};
    if (id>=0) {
        const device uchar *w=packed+params[0]+(uint(id)*params[1]+r)*params[2];
        uint cols=params[4], start=(t/uint(params[3]))*cols;
        if (FMT==8) {
            // Eight lanes share a scale. Four adjacent signed bytes per lane.
            for (uint j=4*lane;j<cols;j+=128) {
                const device uchar *p=w+34*(j/32);
                float4 v=float4(*reinterpret_cast<const device packed_char4 *>(p+2+j%32))*q4_half(p);
                for (uint b=0;b<TILE;b++) {
                    uint i=start+b*cols+j;
                    acc[b]+=dot(v,float4(x[i],x[i+1],x[i+2],x[i+3]));
                }
            }
        } else {
            for (uint j=lane;j<cols;j+=32) {
                float v=q4_value(w+(j/BLOCK)*BYTES,j%BLOCK,FMT);
                for (uint b=0;b<TILE;b++) acc[b]=fma(v,x[start+b*cols+j],acc[b]);
            }
        }
    }
    for (uint b=0;b<TILE;b++) {
        float result=simd_sum(acc[b]);
        if (lane==0) y[(t+b)*params[1]+r]=result;
    }
)MSL";

array matvec(const Q4Matrix& m,const array& x,const array& routes,int n,int repeat) {
    static auto kernel=mx::fast::metal_kernel("cf_q4_dot",{"packed","x","routes","params"},
                                             {"y"},body,helpers);
    int block=32;
    switch (m.type) {
    case GG_Q3_K: case GG_Q4_K: case GG_Q5_K: case GG_Q6_K: case GG_IQ4_XS: block=256; break;
    case GG_Q8_0: case GG_IQ4_NL: case GG_F16: case GG_BF16: case GG_F32: break;
    default: throw std::runtime_error("unsupported GGML type for MLX");
    }
    int offset;
    const auto& w=buffer(m,offset);
    array params({offset,m.rows,int(gg_row_bytes(m.type,m.cols)),repeat,m.cols},mx::int32);
    // Cache the traced graph, passing the weight buffer and byte offset
    // as inputs so all layers of one shape reuse the same compiled kernel.
    using Fn=std::function<std::vector<array>(const std::vector<array>&)>;
    static std::map<std::tuple<int,int,int,int>,Fn> compiled;
    int tile=m.banks>1 ? 1 : n%4==0 ? 4 : n%2==0 ? 2 : 1;
    auto& run=compiled[{m.type,m.rows,n,tile}];
    if (!run) {
        int type=m.type,rows=m.rows;
        run=mx::compile(Fn([=](const std::vector<array>& args) {
            return kernel(args,{{n,rows}},{mx::float32},{rows*32,n/tile,1},{128,1,1},
                          {{"TILE",tile},{"BLOCK",block},{"BYTES",int(gg_row_bytes(type,block))},{"FMT",type}},
                          std::nullopt,false,mx::Device::gpu);
        }));
    }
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
    auto gate=matvec(m[0],input,routes,n*k,k);
    auto up=matvec(m[1],input,routes,n*k,k);
    auto hidden=mx::multiply(mx::multiply(gate,mx::sigmoid(gate)),up);
    return matvec(m[2],hidden,routes,n*k,1);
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
    auto down=matvec(hc[0],xn,routes,n,1);
    auto inject=mx::slice(down,{0,256},{n,260});
    auto low=mx::multiply(mx::slice(down,{0,0},{n,256}),array(0.25f));
    auto up=matvec(hc[1],mx::multiply(low,mx::sigmoid(low)),routes,n,1);
    auto gated=mx::reshape(mx::multiply(xn,mx::sigmoid(up)),{n,4,2048});
    auto y=mx::multiply(mx::sum(gated,1),array(0.25f));
    if (ffn) {
        auto scores=matvec(ffn->router,y,routes,n,1);
        // Stable ordering preserves the lower-ID tie break of select_experts.
        auto ids=mx::slice(mx::argsort(mx::negative(scores),1),{0,0},{n,8});
        auto mass=mx::softmax(mx::take_along_axis(scores,ids,1),1,true);
        auto selected=mx::astype(mx::reshape(ids,{n*8}),mx::int32);
        auto expert=feed(ffn->experts,y,selected,n,8);
        auto weighted=mx::multiply(mx::reshape(expert,{n,8,2048}),mx::reshape(mass,{n,8,1}));
        auto shared=feed(ffn->shared,y,routes,n,1);
        auto gate=mx::sigmoid(matvec(ffn->shared_gate,y,routes,n,1));
        y=mx::add(mx::sum(weighted,1),mx::multiply(shared,gate));
    }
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
    profile=getenv("CFLLM_Q4_MLX_PROFILE")!=nullptr;
    if (profile) std::atexit(report);
    return &api;
} catch (const std::exception& e) {
    fprintf(stderr,"MLX initialization: %s\n",e.what());
    return nullptr;
}
