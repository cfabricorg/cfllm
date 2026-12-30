#include "../src/kernels/q4-mlx.h"
extern "C" {
#include "../src/kernels/ggml.h"
#include "../src/kernels/qwen4.h"
#include "../src/kernels/cuda/attention.h"
float cf_dot(const float *,const float *,int);
}
#include <algorithm>
#include <chrono>
#include <vector>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <unistd.h>

static Q4Matrix matrix(int type,int rows,int cols,int banks,bool ranked=false) {
    long stride=gg_row_bytes(type,cols);
    long len=stride*rows*banks+getpagesize();
    auto p=(unsigned char *)mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if (p==MAP_FAILED) abort();
    auto data=p+96;
    int block=type==GG_Q8_0 || type==GG_IQ4_NL ? 32 : 256;
    int bytes=gg_row_bytes(type,block);
    for (long i=0;i<rows*banks*cols/block;i++) {
        unsigned char *a=data+i*bytes;
        for (int j=0;j<bytes;j++) a[j]=i*23+j*67+55;
        if (type==GG_Q3_K) a[109]=0x08;
        else if (type==GG_Q6_K) a[209]=0x04;
        else a[1]=0x0c;
        if (type==GG_Q4_K || type==GG_Q5_K) a[3]=0x13;
        if (type==GG_F16) for (int j=1;j<bytes;j+=2) a[j]=j%4==1 ? 0x24 : 0xa4;
        if (type==GG_BF16) for (int j=1;j<bytes;j+=2) a[j]=0x3c;
    }
    if (type==GG_F32) {
        auto f=(float *)data;
        for (int i=0;i<rows*cols;i++) f[i]=0;
        if (ranked) for (int i=0;i<10;i++) f[i*cols]=float(i+1);
    }
    if (mprotect(p,len,PROT_READ)) abort();
    return {data,type,rows,cols,banks};
}

static float dot(const Q4Matrix& m,int r,const float *x) {
    float w[8192],s=0;
    if (m.type==GG_F32) {
        for (int j=0;j<m.cols;j++) s+=((const float *)m.data)[r*m.cols+j]*x[j];
        return s;
    }
    if (gg_unpack(m.data+r*gg_row_bytes(m.type,m.cols),m.type,w,m.cols)) abort();
    for (int j=0;j<m.cols;j++) s+=w[j]*x[j];
    return s;
}

static void check(float actual,float ref,int type) {
    if (!std::isfinite(actual) || fabs(actual-ref)>0.0001*(1+fabs(ref))) {
        fprintf(stderr,"type %d: %g expected %g\n",type,actual,ref);
        exit(1);
    }
}

// A full mixer with eight selected experts, including the shared FFN.
// Use short hidden rows in the experts to keep the fixture small.
static void mixer(const Q4MLX *api) {
    Q4Matrix hc[]={matrix(GG_Q8_0,260,8192,1),matrix(GG_Q8_0,8192,256,1)};
    Q4FeedForward ff={
        matrix(GG_F32,256,2048,1),matrix(GG_F32,1,2048,1),
        {matrix(GG_Q8_0,32,2048,1),matrix(GG_Q8_0,32,2048,1),matrix(GG_Q8_0,2048,32,1)},
        {matrix(GG_Q3_K,32,2048,10),matrix(GG_Q5_K,32,2048,10),matrix(GG_Q8_0,2048,32,10)}
    };
    float x[2*8192],a[4096],b[4096],inject[8];
    for (int i=0;i<16384;i++) x[i]=((i*71)%57-28)/57.f;
    float projected[64],*ys[]={projected};
    if (api->mix(hc,nullptr,x,2,a,inject,ff.shared,1,ys)) abort();
    for (int i=0;i<64;i++)
        check(projected[i],dot(ff.shared[0],i%32,a+i/32*2048),-3);
    for (int t=0;t<2;t++) {
        float low[256],ref[2048]={};
        for (int i=0;i<256;i++) {
            float z=dot(hc[0],i,x+t*8192)*.25f;
            low[i]=z/(1+expf(-z));
        }
        for (int i=0;i<4;i++) check(inject[4*t+i],dot(hc[0],256+i,x+t*8192),8);
        for (int i=0;i<8192;i++) ref[i%2048]+=.25f*x[t*8192+i]/(1+expf(-dot(hc[1],i,low)));
        for (int i=0;i<2048;i++) check(a[t*2048+i],ref[i],8);
    }
    if (api->mix(hc,&ff,x,2,b,inject,nullptr,0,nullptr)) abort();
    for (int t=0;t<2;t++) {
        float ref[2048]={},mass[8],total=0;
        // The router scores tie, so lower IDs win.
        for (int i=0;i<8;i++) {
            mass[i]=expf(dot(ff.router,i,a+t*2048));
            total+=mass[i];
        }
        for (int i=0;i<=8;i++) {
            const auto *m=i==8 ? ff.shared : ff.experts;
            int id=i==8 ? 0 : i;
            float w=i==8 ? 1/(1+expf(-dot(ff.shared_gate,0,a+t*2048))) : mass[i]/total;
            float h[32];
            for (int j=0;j<32;j++) {
                float g=dot(m[0],id*32+j,a+t*2048);
                h[j]=g/(1+expf(-g))*dot(m[1],id*32+j,a+t*2048);
            }
            for (int j=0;j<2048;j++) ref[j]+=w*dot(m[2],id*2048+j,h);
        }
        for (int i=0;i<2048;i++) check(b[t*2048+i],ref[i],-2);
    }
    // Rank ten banks by increasing score and check the weighted top eight.
    ff.router=matrix(GG_F32,256,2048,1,true);
    for (int t=0;t<2;t++) {
        x[t*8192]=x[t*8192+2048]=x[t*8192+4096]=x[t*8192+6144]=.5f;
    }
    if (api->mix(hc,nullptr,x,2,a,inject,nullptr,0,nullptr) ||
        api->mix(hc,&ff,x,2,b,inject,nullptr,0,nullptr)) abort();
    int ids[16],widths[]={8,8};
    float weights[16],routed[4096];
    for (int t=0;t<2;t++) {
        float total=0;
        for (int k=0;k<8;k++) {
            ids[8*t+k]=9-k;
            total+=weights[8*t+k]=expf(dot(ff.router,9-k,a+t*2048));
        }
        for (int k=0;k<8;k++) weights[8*t+k]/=total;
    }
    if (api->moe(ff.experts,a,2,ids,widths,weights,routed)) abort();
    for (int t=0;t<2;t++) {
        float h[32];
        for (int j=0;j<32;j++) {
            float g=dot(ff.shared[0],j,a+t*2048);
            h[j]=g/(1+expf(-g))*dot(ff.shared[1],j,a+t*2048);
        }
        for (int i=0;i<2048;i++) check(b[t*2048+i],routed[t*2048+i]+.5f*dot(ff.shared[2],i,h),-8);
    }

    // Compare the batched graph with isolated projections and CPU
    // residual/RMS normalization, both inside a chain and at a boundary.
    unsigned short norm[8192];
    for (int i=0;i<8192;i++) norm[i]=(i%2 ? 0x3d80 : 0xbd80);
    Q4MLXBlock block={matrix(GG_Q8_0,2048,4096,1),{hc[0],hc[1]},
                      {hc[0],hc[1]},{ff.shared[0]},&ff,norm,norm,1};
    float ctx[8192],streams[16384],ref[16384],xn[16384],ys0[4096],gate0[8],pred[64];
    float *result[]={ys0},*next[]={pred};
    for (int n:{1,2,1}) for (int chain:{0,1}) {
        block.attn_norm=chain ? norm : nullptr;
        block.count=chain;
        for (int i=0;i<8192;i++) ctx[i]=x[i]*.125f;
        for (int i=0;i<16384;i++) streams[i]=ref[i]=x[i];
        x[7]+=.01f; // Reuse compiled graphs with changed input.
        for (int i=0;i<8;i++) gate0[i]=inject[i]=.25f*i-1;
        if (api->project(&block.output,1,ctx,n,result)) abort();
        for (int step=0;step<2;step++) {
            for (int r=0;r<n*4;r++) {
                float gain=2.f/(1+expf(-.25f*gate0[r]));
                double ss=0;
                for (int j=0;j<2048;j++) {
                    float v=ref[r*2048+j]+=gain*ys0[r/4*2048+j];
                    ss+=v*v;
                }
                float scale=1/sqrt(ss/2048+1e-6);
                for (int i=r*2048;i<(r+1)*2048;i++)
                    xn[i]=ref[i]*scale*(i%2 ? 1.0625f : .9375f);
            }
            if (!step && api->mix(hc,&ff,xn,n,ys0,gate0,nullptr,0,nullptr)) abort();
        }
        if (chain && api->mix(hc,nullptr,xn,n,ys0,gate0,ff.shared,1,next)) abort();
        if (chain) {
            // The vocabulary mixer omits injection rows and projects
            // only the final token of the prompt tile.
            Q4MLXBlock head=block;
            head.attn[0].rows=256;
            if (q4_mlx_block(&head,n,ctx,streams,inject,nullptr,ys)) abort();
            for (int i=0;i<32;i++) check(projected[i],pred[(n-1)*32+i],-12);
            int best=-1;
            if (q4_mlx_greedy(nullptr,&head,nullptr,0,n,ctx,streams,inject,&best) ||
                best!=std::max_element(projected,projected+32)-projected) abort();
            int verified[2]={-1,-1};
            if (q4_mlx_verify(nullptr,&head,nullptr,0,n,ctx,streams,inject,verified)) abort();
            for (int t=0;t<n;t++) {
                float *row=pred+32*t;
                if (verified[t]!=std::max_element(row,row+32)-row) abort();
            }
            // Tie across SIMD groups, including a one-token final chunk.
            // Replace only the head while reusing the layer and trace width.
            static auto tied=matrix(GG_F32,513,2048,1);
            head.next[0]=tied;
            if (q4_mlx_greedy(nullptr,&head,nullptr,0,n,ctx,streams,inject,&best) || best!=0) abort();
            if (q4_mlx_verify(nullptr,&head,nullptr,0,n,ctx,streams,inject,verified)) abort();
            for (int t=0;t<n;t++) if (verified[t]!=0) abort();
        }
        if (q4_mlx_block(&block,n,ctx,streams,inject,a,ys)) abort();
        for (int i=0;i<n*8192;i++) check(streams[i],ref[i],-4);
        if (chain) {
            for (int i=0;i<n*2048;i++) check(a[i],ys0[i],-5);
            for (int i=0;i<n*4;i++) check(inject[i],gate0[i],-6);
            for (int i=0;i<n*32;i++) check(projected[i],pred[i],-7);
        }
    }
}

// Reference the recurrent math independently, including GGUF head order.
// Compare continuation both with a resident cache and after a prefix copy.
static void recurrent(const Q4MLX *api,const Q4MLXBlock& block) {
    Q4MLXBlock blocks[]={block,block};
    blocks[1].attn_norm=nullptr;
    blocks[1].count=0;
    unsigned short filter[32768];
    float norm[128],dt[32];
    double slope[32];
    for (int i=0;i<32768;i++) filter[i]=0x3d80+(i%4)*128;
    for (int i=0;i<128;i++) norm[i]=.6f+i*.001f;
    for (int i=0;i<32;i++) { dt[i]=i*.01f; slope[i]=-.1-i*.02; }
    std::vector<float> memory(524288),history(24576);
    for (int i=0;i<524288;i++) memory[i]=(i%73-36)*.001f;
    for (int i=0;i<24576;i++) history[i]=(i%41-20)*.012f;
    auto mem=memory,hist=history;
    void *cache=nullptr,*prefix=nullptr;
    Q4MLXDelta d={filter,norm,dt,slope,hist.data(),mem.data(),&cache};
    float ctx[16384],x[16384],ref[16384],gate[8],inj[8],y[4096],p[24704];
    void *kv=nullptr;
    auto attn=q4_mlx_attention();
    float *keys,*values;
    if (attn->resize(&kv,512,&keys,&values)) abort();
    for (int i=0;i<512*512;i++) {
        keys[i]=(i%47-23)*.01f;
        values[i]=(i%29-14)*.05f;
    }
    for (int n:{2,1,1}) {
        // The first recurrent layer starts with normalized streams.
        // Subsequent layers start with a projected attention result.
        blocks[0].output.data=n==2 ? nullptr : block.output.data;
        for (int i=0;i<n*8192;i++) ctx[i]=(i%41-20)*.02f;
        for (int i=0;i<n*8192;i++) x[i]=ref[i]=(i%91-45)*.01f;
        for (int i=0;i<n*4;i++) gate[i]=inj[i]=.2f*i;
        float *next[]={p,p+n*8192,p+n*12288,p+n*12320};
        if (n==1) {
            // Compare a deferred attention input through a recurrent
            // layer with a synchronous read followed by the CPU reference.
            if (attn->run(kv,511,n,x,nullptr,ctx) ||
                attn->run(kv,511,n,x,nullptr,nullptr) ||
                q4_mlx_attention_chain(kv,blocks,&d,1,n,x,gate,nullptr,nullptr)) abort();
        } else if (q4_mlx_chain(blocks,&d,1,n,ctx,x,gate,nullptr,nullptr)) abort();
        if (n==2) {
            if (api->mix(block.attn,nullptr,ctx,n,y,inj,block.next,4,next)) abort();
        } else if (q4_mlx_block(blocks,n,ctx,ref,inj,y,next)) abort();
        for (int t=0;t<n;t++) {
            float *row=p+t*8192;
            for (int i=0;i<8192;i++) {
                float *h=history.data()+i*3;
                float z=h[0]*.0625f+h[1]*.125f+h[2]*.25f+row[i]*.5f;
                h[0]=h[1]; h[1]=h[2]; h[2]=row[i];
                row[i]=z/(1+expf(-z));
            }
            for (int h=0;h<32;h++) {
                float *q=row+h%16*128,*k=q+2048,*v=row+4096+h*128;
                float *out=ctx+t*4096+h*128,*z=next[1]+t*4096+h*128;
                double decay=exp(slope[h]*log1p(exp(next[2][32*t+h]+dt[h])));
                double beta=1/(1+exp(-next[3][32*t+h]));
                double qq=1e-6,kk=1e-6,ss=0;
                for (int i=0;i<128;i++) { qq+=q[i]*q[i]; kk+=k[i]*k[i]; }
                for (int j=0;j<128;j++) {
                    float *w=memory.data()+h*16384+j*128;
                    double pred=0,value=0;
                    for (int i=0;i<128;i++) pred+=w[i]*k[i];
                    double delta=(v[j]-decay*pred/sqrt(kk))*beta/sqrt(kk);
                    for (int i=0;i<128;i++) {
                        w[i]=decay*w[i]+delta*k[i];
                        value+=q[i]*w[i];
                    }
                    out[j]=value/sqrt(qq*128);
                    ss+=out[j]*out[j];
                }
                for (int i=0;i<128;i++)
                    out[i]=out[i]*norm[i]/sqrt(ss/128+1e-6)/(1+exp(-z[i]));
            }
        }
        if (q4_mlx_block(blocks+1,n,ctx,ref,inj,nullptr,nullptr)) abort();
        for (int i=0;i<n*8192;i++) check(x[i],ref[i],-9);
        if (prefix) {
            // The snapshot must still contain the prior tile's state.
            std::vector<float> prior(524288),prev(24576);
            q4_mlx_state(prefix,prev.data(),prior.data(),1);
            if (prev!=hist || prior!=mem) abort();
            prefix=nullptr;
        }
        if (n==2 && !(prefix=q4_mlx_clone(cache))) abort();
        q4_mlx_state(cache,hist.data(),mem.data(),n==1);
        if (n==1) cache=nullptr;
        for (int i=0;i<24576;i++) check(hist[i],history[i],-10);
        for (int i=0;i<524288;i++) check(mem[i],memory[i],-11);
    }
    if (attn->resize(&kv,0,nullptr,nullptr)) abort();
}

static void cpu_attention(int pos,int n,const float *q,const float *keys,const float *values,
                          const int *lists,float *ref) {
    for (int t=0;t<n;t++) for (int h=0;h<16;h++) {
        const int *list=lists ? lists+t*ATTENTION_STRIDE : nullptr;
        int count=list ? list[0] : pos+t+1,base=h/8*256;
        bool indexed=count<pos+t+1;
        float scores[ATTENTION_STRIDE],peak=-1e30f;
        const float *query=q+(t*16+h)*512;
        float *dst=ref+(t*16+h)*256;
        for (int j=0;j<count;j++) {
            int row=indexed ? list[j+1] : j;
            scores[j]=cf_dot(query,keys+row*512+base,256)/16;
            peak=std::max(peak,scores[j]);
        }
        if (indexed) cf_sparse_values(scores,values+base,query+256,dst,list+1,count,peak);
        else cf_attention_values(scores,values+base,query+256,dst,count,peak);
    }
}

// A pending context belongs to a single layer cache. Evaluate the same
// projection with an intervening CPU copy and as part of the lazy graph.
static void attention_chain(const Q4MLXBlock& block) {
    auto api=q4_mlx_attention();
    void *cache=nullptr;
    float *keys,*values;
    if (api->resize(&cache,2048,&keys,&values)) abort();
    for (int j=0;j<2048*512;j++) {
        keys[j]=(j%13-6)*.125f;
        values[j]=(j%37-18)*.0625f;
    }
    float q[8192],x[8192],ref[8192],ctx[4096],gate[4],mixed[2048],p[12352];
    float *next[]={p,p+8192,p+12288,p+12320};
    for (int j=0;j<8192;j++) q[j]=(j%29-14)*.0625f;
    auto run=[&](int chain,int length,bool cpu=false) {
        for (int i=0;i<8192;i++) x[i]=q[i];
        for (int i=0;i<4;i++) gate[i]=.25f*i;
        if (cpu) cpu_attention(length-1,1,q,keys,values,nullptr,ctx);
        else if (api->run(cache,length-1,1,q,nullptr,chain ? nullptr : ctx)) abort();
        if (chain) {
            if (q4_mlx_attention_chain(cache,&block,nullptr,0,1,x,gate,mixed,next)) abort();
        } else if (q4_mlx_block(&block,1,ctx,x,gate,mixed,next)) abort();
    };
    for (int length:{256,384,2048}) {
        run(0,length);
        std::copy(x,x+8192,ref);
        run(0,length,true);
        for (int j=0;j<8192;j++) check(x[j],ref[j],-15);
        run(1,length);
        for (int j=0;j<8192;j++) check(x[j],ref[j],-14);
    }
    if (!q4_mlx_attention_chain(cache,&block,nullptr,0,1,x,gate,mixed,next)) abort();
    // Compare two consecutive blocks with and without a residual round trip.
    for (int rows:{1,8}) {
        std::vector<float> query(rows*8192),streams(query.size()),context(rows*4096);
        std::vector<float> gates(rows*4),mix(rows*2048),projections(rows*12352);
        float *dst[]={projections.data(),projections.data()+8192*rows,
                      projections.data()+12288*rows,projections.data()+12320*rows};
        for (int i=0;i<rows*8192;i++) query[i]=(i%29-14)*.0625f;
        auto pair=[&](bool bridge) {
            streams=query;
            for (int i=0;i<rows*4;i++) gates[i]=.25f*i;
            if (bridge) {
                if (q4_mlx_bridge(nullptr,cache,&block,nullptr,0,rows,context.data(),streams.data(),
                                  gates.data(),mix.data(),dst)) abort();
                std::fill(streams.begin(),streams.end(),19.f);
                std::fill(gates.begin(),gates.end(),19.f);
            } else if (q4_mlx_block(&block,rows,context.data(),streams.data(),gates.data(),mix.data(),dst)) abort();
            if (api->run(cache,512-rows,rows,query.data(),nullptr,nullptr) ||
                q4_mlx_attention_chain(cache,&block,nullptr,0,rows,streams.data(),gates.data(),mix.data(),dst)) abort();
        };
        if (api->run(cache,512-rows,rows,query.data(),nullptr,context.data())) abort();
        pair(false);
        auto reference=streams;
        pair(true);
        for (int j=0;j<rows*8192;j++) check(streams[j],reference[j],-17);
    }
    if (getenv("CFLLM_Q4_MLX_BENCH")) {
        using Clock=std::chrono::steady_clock;
        for (int length:{32,64,128,256,384,512,2048}) {
            bool cpu=length!=2048;
            double us[2][51];
            for (int i=-4;i<51;i++) for (int j=0;j<2;j++) {
                int chain=(i+j+4)%2;
                auto start=Clock::now();
                run(chain,length,cpu && !chain);
                if (i>=0) us[chain][i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            }
            for (auto& row:us) std::sort(row,row+51);
            printf("attention + MLX block length=%d %s %.1f chained %.1f us %.2fx\n",
                   length,cpu ? "CPU" : "separate MLX",us[0][25],us[1][25],us[0][25]/us[1][25]);
        }
    }
    if (api->resize(&cache,0,nullptr,nullptr)) abort();
}

// Alternate the two paths within a process to reduce the effect of
// competing GPU work. Use Unsloth's recurrent layer projection sizes
// and eight resident experts. This is a block benchmark, not token timing.
static void benchmark(const Q4MLX *api) {
    Q4Matrix hc[]={matrix(GG_Q8_0,260,8192,1),matrix(GG_Q8_0,8192,256,1)};
    Q4FeedForward ff={
        matrix(GG_F32,256,2048,1),matrix(GG_F32,1,2048,1),
        {matrix(GG_Q8_0,512,2048,1),matrix(GG_Q8_0,512,2048,1),matrix(GG_Q8_0,2048,512,1)},
        {matrix(GG_IQ4_XS,512,2048,8),matrix(GG_IQ4_XS,512,2048,8),matrix(GG_Q5_K,2048,512,8)}
    };
    unsigned short norm[8192]={};
    Q4MLXBlock block={matrix(GG_Q8_0,2048,4096,1),{hc[0],hc[1]},{hc[0],hc[1]},
        {matrix(GG_Q8_0,8192,2048,1),matrix(GG_Q8_0,4096,2048,1),
         matrix(GG_Q8_0,32,2048,1),matrix(GG_Q8_0,32,2048,1)},&ff,norm,norm,4};
    recurrent(api,block);
    attention_chain(block);
    if (!getenv("CFLLM_Q4_MLX_BENCH")) return;
    for (int n:{1,8}) {
        int ids[64],widths[8];
        float mass[64],input[16384],result[16384];
        for (int i=0;i<64;i++) {
            widths[i/8]=8;
            ids[i]=(i+i/8)%8;
            mass[i]=.125f;
        }
        for (int i=0;i<16384;i++) input[i]=(i%23-11)*.03f;
        double us[51];
        for (int i=-5;i<51;i++) {
            auto start=std::chrono::steady_clock::now();
            if (api->moe(ff.experts,input,n,ids,widths,mass,result)) abort();
            if (i>=0) us[i]=std::chrono::duration<double,std::micro>(
                std::chrono::steady_clock::now()-start).count();
        }
        std::sort(us,us+51);
        printf("MLX 8 experts n=%d median %.1f us\n",n,us[25]);
    }
    float ctx[4096],x[8192],xn[8192],y[2048],inject[4],p[12352];
    float *out[]={y},*next[]={p,p+8192,p+12288,p+12320};
    for (int i=0;i<4096;i++) ctx[i]=((i*71)%57-28)/57.f;
    auto run=[&](bool chain) {
        for (int i=0;i<8192;i++) x[i]=ctx[i%4096];
        for (int i=0;i<4;i++) inject[i]=.25f*i;
        if (chain) {
            if (q4_mlx_block(&block,1,ctx,x,inject,y,next)) abort();
            return;
        }
        if (api->project(&block.output,1,ctx,1,out)) abort();
        for (int step=0;step<2;step++) {
            for (int r=0;r<4;r++) {
                float gain=2.f/(1+expf(-.25f*inject[r])),ss=0;
                for (int j=0;j<2048;j++) {
                    float v=x[r*2048+j]+=gain*y[j];
                    ss+=v*v;
                }
                float scale=1/sqrtf(ss/2048+1e-6f);
                for (int i=r*2048;i<(r+1)*2048;i++) xn[i]=x[i]*scale;
            }
            if (api->mix(hc,step ? nullptr : &ff,xn,1,y,inject,block.next,step ? 4 : 0,next)) abort();
        }
    };
    using Clock=std::chrono::steady_clock;
    double us[2][51];
    for (int i=-3;i<51;i++) for (int j=0;j<2;j++) {
        int chain=(i+j)&1;
        auto start=Clock::now();
        run(chain);
        if (i>=0) us[chain][i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
    for (auto& row:us) std::sort(row,row+51);
    printf("MLX block median: separate %.1f us, chained %.1f us (%.2fx)\n",us[0][25],us[1][25],us[0][25]/us[1][25]);
    // Include the CPU validation and stable argmax in the readback path.
    Q4MLXBlock head=block;
    head.count=1;
    head.attn[0].rows=256;
    head.next[0]=matrix(GG_Q4_K,248320,2048,1);
    std::vector<float> logits(head.next[0].rows);
    float *scores[]={logits.data()};
    int ids[2]={};
    for (int i=-4;i<31;i++) for (int j=0;j<2;j++) {
        int device=(i+j+4)%2;
        auto start=Clock::now();
        if (device) {
            if (q4_mlx_greedy(nullptr,&head,nullptr,0,1,ctx,x,inject,ids+1)) abort();
        } else {
            if (q4_mlx_block(&head,1,ctx,x,inject,nullptr,scores)) abort();
            ids[0]=0;
            for (int k=0;k<head.next[0].rows;k++) {
                if (!(logits[k]>-1e20f && logits[k]<1e20f)) abort();
                if (logits[k]>logits[ids[0]]) ids[0]=k;
            }
        }
        if (i>=0) us[device][i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if (j && ids[0]!=ids[1]) abort();
    }
    for (auto& row:us) std::sort(row,row+31);
    printf("MLX block + greedy head CPU %.1f GPU %.1f us %.2fx\n",us[0][15],us[1][15],us[0][15]/us[1][15]);
}

static void routed(const Q4MLX *api,int type,const float *x,float *a) {
    Q4Matrix m[]={matrix(type,256,512,3),matrix(GG_IQ4_XS,256,512,3),matrix(GG_Q5_K,512,256,3)};
    int ids[16]={2,0,1,0,0,0,0,0,1},widths[]={3,1};
    float mass[16]={.5,.3,.2,0,0,0,0,0,1};
    if (api->moe(m,x,2,ids,widths,mass,a)) abort();
    float single[512];
    if (api->moe(m,x,1,ids,widths,mass,single)) abort();
    for (int j=0;j<512;j++) check(single[j],a[j],-16);
    for (int t=0;t<2;t++) {
        float ref[512]={};
        for (int k=0;k<widths[t];k++) {
            int id=ids[t*8+k];
            float h[256];
            for (int r=0;r<256;r++) {
                float g=dot(m[0],id*256+r,x+t*512);
                h[r]=g/(1+expf(-g))*dot(m[1],id*256+r,x+t*512);
            }
            for (int r=0;r<512;r++) ref[r]+=mass[t*8+k]*dot(m[2],id*512+r,h);
        }
        for (int r=0;r<512;r++) check(a[t*512+r],ref[r],-1);
    }
}

// Use the same CFabric CPU kernels as the host decoder, including its
// per-query sparse list and the second 256 channels of each query as gate.
static void attention() {
    const auto *api=q4_mlx_attention();
    void *cache=nullptr;
    float *keys,*values;
    if (api->resize(&cache,512,&keys,&values)) abort();
    keys[73]=.625f;
    values[84]=-.375f;
    if (api->resize(&cache,4096,&keys,&values) || keys[73]!=.625f || values[84]!=-.375f) abort();
    std::vector<float> q(8*8192),out(8*4096),ref(out.size());
    std::vector<int> lists(8*ATTENTION_STRIDE,-1);
    unsigned seed=39;
    auto random=[&](){ seed=seed*1664525u+1013904223u; return (int(seed>>16)-32768)/32768.f; };
    for (auto& f:q) f=random()*2;
    for (int i=0;i<4096*512;i++) { keys[i]=random()*2; values[i]=random(); }
    auto run=[&](int pos,int n,bool sparse) {
        for (int t=0;t<n;t++) {
            int *list=lists.data()+t*ATTENTION_STRIDE;
            int end=pos+t+1;
            list[0]=end<ATTENTION_STRIDE ? end : 2048+end%4;
            if (list[0]<end) for (int j=0;j<list[0];j++) list[j+1]=end-1-(j*37)%2051;
        }
        auto cpu=[&]() {
            cpu_attention(pos,n,q.data(),keys,values,lists.data(),ref.data());
        };
        auto gpu=[&]() {
            if (api->run(cache,pos,n,q.data(),sparse ? lists.data() : nullptr,out.data())) abort();
        };
        cpu();
        gpu();
        for (int i=0;i<n*4096;i++) check(out[i],ref[i],-13);
        if (getenv("CFLLM_Q4_MLX_TUNE")) {
            if (pos+n<512 || (n!=1 && n!=8)) return;
            using Clock=std::chrono::steady_clock;
            double us[31];
            for (int i=-4;i<31;i++) {
                auto start=Clock::now();
                gpu();
                if (i>=0) us[i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            }
            std::sort(us,us+31);
            printf("%d %d %.3f\n",n,pos+n,us[15]);
            return;
        }
        if (!getenv("CFLLM_Q4_MLX_BENCH") || pos<100) return;
        using Clock=std::chrono::steady_clock;
        double us[2][11];
        for (int i=0;i<11;i++) for (int j=0;j<2;j++) {
            int device=(i+j)%2;
            auto start=Clock::now();
            if (device) gpu(); else cpu();
            us[device][i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        }
        for (auto& row:us) std::sort(row,row+11);
        printf("attention pos=%d n=%d CPU %.1f MLX %.1f us %.2fx\n",pos,n,us[0][5],us[1][5],us[0][5]/us[1][5]);
    };
    run(0,1,false);
    run(30,4,false);
    run(127,1,false);
    run(254,1,false);
    run(255,1,false);
    run(255,1,true);
    run(383,1,false);
    run(63,8,false);
    run(511,1,false);
    run(504,8,false);
    run(2047,1,false);
    run(2040,8,false);
    run(2048,8,true);
    run(4095,1,true);
    run(4088,8,true);
    // A cached graph must consume live KV and query inputs.
    values[0]+=3;
    q[0]+=2;
    run(255,1,false);
    run(4088,8,true);
    lists[0]=1;
    lists[1]=100;
    if (!api->run(cache,99,1,q.data(),lists.data(),out.data()) ||
        !api->run(cache,4096,1,q.data(),nullptr,out.data())) abort();
    if (api->resize(&cache,0,nullptr,nullptr) || cache) abort();
}

int main() {
    auto api=q4_mlx_init();
    if (!api) return 1;
    attention();
    if (getenv("CFLLM_Q4_MLX_TUNE")) return 0;
    float x[4096],a[4096],b[4096],*out[]={a,b};
    for (int i=0;i<4096;i++) x[i]=((i*71)%57-28)/57.f;
    int types[]={GG_Q3_K,GG_Q4_K,GG_Q5_K,GG_Q6_K,GG_Q8_0,GG_IQ4_XS,GG_IQ4_NL,GG_BF16,GG_F16};
    for (int type:types) {
        Q4Matrix m[]={matrix(type,512,512,1),matrix(GG_Q8_0,32,512,1)};
        for (int n=1;n<=8;n++) {
            if (api->project(m,2,x,n,out)) return 1;
            for (int j=0;j<2;j++) for (int i=0;i<n*m[j].rows;i++)
                check(out[j][i],dot(m[j],i%m[j].rows,x+(i/m[j].rows)*512),m[j].type);
        }
    }
    for (int type:{GG_F16,GG_BF16}) {
        auto m=matrix(type,32,512,1);
        m.cols=511;
        if (api->project(&m,1,x,3,out)) return 1;
        for (int i=0;i<3*m.rows;i++)
            check(a[i],dot(m,i%m.rows,x+(i/m.rows)*m.cols),type);
    }
    for (int type:{GG_Q3_K,GG_Q4_K,GG_Q6_K,GG_IQ4_XS}) routed(api,type,x,a);
    if (getenv("CFLLM_Q4_MLX_BENCH")) for (int type:{GG_Q3_K,GG_Q6_K,GG_IQ4_XS,GG_Q8_0}) {
        Q4Matrix weights=matrix(type,4096,4096,1);
        std::vector<float> input(8*4096),output(8*4096);
        for (int i=0;i<8*4096;i++) input[i]=x[i%4096];
        float *dst[]={output.data()};
        for (int n:{1,3,4,5,6,7,8}) {
            double us[51];
            for (int i=-5;i<51;i++) {
                auto start=std::chrono::steady_clock::now();
                if (api->project(&weights,1,input.data(),n,dst)) return 1;
                if (i>=0) us[i]=std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count();
            }
            std::sort(us,us+51);
            const char *name=type==GG_Q3_K ? "Q3_K" : type==GG_Q6_K ? "Q6_K" :
                             type==GG_IQ4_XS ? "IQ4_XS" : "Q8_0";
            printf("MLX %s 4096x4096 n=%d median %.1f us\n",name,n,us[25]);
        }
    }
    mixer(api);
    benchmark(api);
    puts("MLX GGUF projections, attention, mixers, routed experts and recurrent state passed");
}
