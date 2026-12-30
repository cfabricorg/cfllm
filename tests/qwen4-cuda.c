#include "../src/kernels/cuda.h"
#include "../src/kernels/qwen4.h"
#include "../src/kernels/draft.h"
#include "../src/models/qroute.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// The parallel reductions reorder FP32 operations. Check every element
// against the CPU path, including every recurrent state coefficient.
static int different(float x,float ref) {
    return !(fabs(x-ref)<=0.00005*(1.0+fabs(ref)));
}

// The nine history rows wrap independently of the verification tile.
// Exercise the interval guard, the exp fallback and cancellation together.
static int ple_rows(void) {
    enum { W=8192, N=8*W };
    static float x[N+1], input[N], current[N+1], ref[N+1], filter[4*W];
    static float history[9*W+1], ring[9*W+1];
    if (!cuda_ple(0,0,x,input,current,history,filter) ||
        !cuda_ple(9,0,x,input,current,history,filter) ||
        !cuda_ple(2,9,x,input,current,history,filter)) return 1;
    for (int i=0; i<4*W; i++) filter[i]=(i%17-8)*0.03125f;
    for (int n=1; n<=8; n++) for (int start=0; start<9; start++) {
        for (int i=0; i<9*W+1; i++) history[i]=ring[i]=(i%31-15)*0.03125f;
        x[N]=ref[N]=current[N]=123;
        for (int j=0; j<N; j++) {
            int r=j/W, i=j%W;
            int k=(start+r)%9;
            float v=(j%43-21)*(j%3 ? 0.015625f : 0.25f);
            current[j]=v;
            float z=v*filter[4*i+3];
            z+=ring[k*W+i]*filter[4*i];
            z+=ring[(k+3)%9*W+i]*filter[4*i+1];
            z+=ring[(k+6)%9*W+i]*filter[4*i+2];
            if (r<n) ring[k*W+i]=v;
            double y=z/(1+exp(-z));
            input[j]=j%5 ? (j%7-3)*0.03125f : 0;
            x[j]=j%5 ? (j%23-11)*0.125f : -y;
            ref[j]=r<n ? x[j]+(input[j]+y) : x[j];
        }
        if (cuda_ple(n,start,x,input,current,history,filter) ||
            memcmp(x,ref,sizeof(x)) || memcmp(history,ring,sizeof(ring)) ||
            current[N]!=123) return 1;
    }
    return 0;
}

static int dense(void) {
    static float inputs[8*8192+1], shifted[8*8192+1];
    float *x=inputs+(((unsigned long)inputs&7)!=0);
    float *odd=shifted+(((unsigned long)shifted&7)==0);
    float actual[9], batch[8*9];
    unsigned short w[9*8192];
    for (int cols=256; cols<=8192; cols*=2) {
        for (int j=0; j<8*cols; j++) x[j]=(j%27-13)*0.03125f;
        for (int i=0; i<9*cols; i++) w[i]=0x3e00+(i%721);
        if (cuda_bf16_four(w,x,batch,9,cols) ||
            cuda_bf16_four(w,x+4*cols,batch+36,9,cols)) return 1;
        for (int i=7; i>=0; i--) {
            if (cuda_bf16(w,x+i*cols,actual,9,cols) ||
                memcmp(actual,batch+i*9,sizeof(actual))) return 1;
        }
        float outputs[10][73];
        CudaOutput group[10];
        for (int i=0; i<10; i++) {
            group[i].weights=w+(i%9)*cols;
            group[i].rows=9-i%9;
            group[i].cols=cols;
            group[i].out=outputs[i];
        }
        for (int n=1; n<=8; n++) {
            // Exercise every fused group width and the queued draft path.
            int counts[]={2,3,4,10};
            for (int c=0; c<4; c++) {
                int count=counts[c];
                memset(outputs,0,sizeof(outputs));
                if (cuda_project_group(n,x,group,count)) return 1;
                for (int i=0; i<count; i++) {
                    int rows=9-i%9;
                    for (int t=0; t<n; t++)
                        if (memcmp(outputs[i]+t*rows,batch+t*9+i%9,rows*sizeof(float))) return 1;
                    if (outputs[i][n*rows]!=0) return 1;
                }
                if (count<10 && outputs[count][0]!=0) return 1;
            }
        }
        // Force four-byte alignment only
        // and compare all widths with the aligned and serial projections.
        memcpy(odd,x,8*cols*sizeof(float));
        for (int n=2; n<=8; n++) {
            if (cuda_project_group(n,odd,group,1) ||
                memcmp(outputs[0],batch,n*9*sizeof(float))) return 1;
        }
        if (!cuda_project_group(9,x,group,10) || !cuda_project_group(8,x,group,11)) return 1;
        // Validate every group before the first launch, even for an
        // invalid span in the third grid or an overflowing row offset.
        group[9].cols=255;
        outputs[0][0]=42;
        if (!cuda_project_group(7,x,group,10) || outputs[0][0]!=42) return 1;
        group[9].cols=cols;
        group[9].rows=0x7fffffff;
        if (!cuda_project_group(8,x,group,10) || outputs[0][0]!=42) return 1;
        for (int r=0; r<9; r++) {
            double sum=0;
            for (int j=0; j<cols; j++) {
                unsigned bits=(unsigned)w[r*cols+j]<<16;
                float v;
                memcpy(&v,&bits,4);
                sum+=v*x[j];
            }
            if (different(actual[r],sum)) return 1;
        }
    }
    return 0;
}

// Compare paired channels for four through eight tokens against
// serial projections. A shifted input must use the general kernel.
static int split_projection(void) {
    static float storage[8*10240+2], result[8*2048+1], ref[8*2048];
    float *x=storage+(((unsigned long)storage&7)!=0);
    int widths[]={512,2048,4096,6144,10240};
    unsigned short *w=malloc(2048*10240*sizeof(*w));
    if (!w) return 1;
    for (int i=0; i<2048*10240; i++) w[i]=0x3c00+(i*17+i/1024)%1093;
    int failed=1;
    for (int k=0; k<5; k++) {
        int cols=widths[k];
        CudaOutput projection={w,result,2048,cols};
        for (int i=0; i<8*cols; i++) x[i]=(i%53-26)*0.03125f;
        for (int t=0; t<8; t++) {
            if (cuda_bf16(w,x+t*cols,ref+t*2048,2048,cols)) goto done;
            int row=t*256+255;
            if (different(ref[t*2048+row],cf_bf16_dot(x+t*cols,w+row*cols,cols))) goto done;
        }
        for (int shift=0; shift<2; shift++) for (int n=4; n<=8; n++) {
            for (int i=0; i<n*cols; i++) x[i+shift]=(i%53-26)*0.03125f;
            memset(result,0,sizeof(result));
            result[n*2048]=37;
            if (cuda_project_group(n,x+shift,&projection,1) || result[n*2048]!=37 ||
                memcmp(result,ref,n*2048*sizeof(float))) goto done;
            // Straddle a strip and finish inside the next one. An even
            // total can still hide an odd matrix boundary in the middle.
            int sizes[][4]={{130,0,0,0},{62,68,2,128},{62,67,3,128},{64,65,0,0}};
            for (int g=0; g<4; g++) {
                CudaOutput ops[4];
                memset(result,0xa7,sizeof(result));
                int count=0, start=0;
                while (count<4 && sizes[g][count]) {
                    int rows=sizes[g][count];
                    float *out=result+n*start+count;
                    ops[count]=(CudaOutput){w+start*cols,out,rows,cols};
                    out[n*rows]=-123;
                    start+=rows;
                    count++;
                }
                if (cuda_project_group(n,x+shift,ops,count)) goto done;
                start=0;
                for (int i=0; i<count; i++) {
                    int rows=ops[i].rows;
                    if (ops[i].out[n*rows]!=-123) goto done;
                    for (int t=0; t<n; t++)
                        if (memcmp(ops[i].out+t*rows,ref+t*2048+start,rows*sizeof(float))) goto done;
                    start+=rows;
                }
            }
        }
    }
    failed=0;
done:
    free(w);
    return failed;
}

extern void cf_hc_silu_row(const float *, float *, int, int);
extern void cf_hc_gate_mix(const float *, const float *, float *, int);
extern void cf_hc_add(float *,const float *,const float *);
// Qwen4 BF16 weights may start four bytes into an eight-byte pair.
// Use exact dyadic inputs and weights so the FP32 and Tensor
// Core reduction trees must agree, including all partial batches.
static int tiled_projections(void) {
    static float x[8*8192], mixed[8*2048], scales[8*4], out[8*12352+1], ref[8*12352];
    static unsigned short down[260*8192];
    unsigned short *base=malloc(2UL*(8192*256+12288*2048+2));
    if (!base) return 1;
    unsigned short *up=base+2, *qkv=up+8192*256, *z=qkv+8192*2048;
    for (int i=0; i<8192*256+12288*2048; i++)
        up[i]=i%3==0 ? 0 : (i*37+i/17)%5<2 ? 0xbf80 : 0x3f80;
    for (int i=0; i<8*8192; i++) x[i]=i%8192 ? (i%13-6)*0.25f : 1;
    // Leave column zero at unit magnitude for the QKV comparison.
    // The remaining columns feed the fractional gate test below.
    for (int i=0; i<8192*256; i++)
        if (i%256 && up[i]) up[i]=(up[i]&0x8000)|0x3b00;
    // SiLU(128) rounds to 128. All gates here are 0 or +/-128.
    down[0]=0x4400;
    CudaMixer m={down,down+256*8192,up,x,mixed,scales};
    CudaPack packing[]={{up,8192,256,&m.tiled_up},{qkv,8192,2048,&m.tiled_qkv},
                        {z,4096,2048,&m.tiled_z}};
    void *owner=NULL;
    packing[2].rows--;
    if (!cuda_pack(packing,3,&owner) || owner || m.tiled_up) return 1;
    packing[2].rows++;
    if (cuda_pack(packing,3,&owner)) return 1;
    // Distinct dyadic inputs exercise every MMA accumulator. Compare each
    // output against the original (shifted) unpacked weight views.
    static float block[EXPERT_BATCH*12288+1], inputs[EXPERT_BATCH*2048+1];
    float *rows=inputs+(((unsigned long)inputs&7)!=0);
    for (int i=0;i<EXPERT_BATCH*2048;i++) rows[i]=((i*3+i/137)%101-50)*0.125f;
    if (!cuda_prompt_qkvz(24,rows+1,m.tiled_qkv,m.tiled_z,block) ||
        !cuda_prompt_qkvz(24,rows,m.tiled_qkv,m.tiled_qkv,block) ||
        !cuda_prompt_qkvz(0,rows,m.tiled_qkv,m.tiled_z,block) ||
        !cuda_prompt_qkvz(23,rows,m.tiled_qkv,m.tiled_z,block) ||
        !cuda_prompt_qkvz(EXPERT_BATCH+24,rows,m.tiled_qkv,m.tiled_z,block)) return 1;
    for (int n=16;n<=EXPERT_BATCH;n+=8) {
        block[n*12288]=123;
        if (cuda_prompt_qkvz(n,rows,m.tiled_qkv,m.tiled_z,block) || cuda_worker_wait() ||
            block[n*12288]!=123) return 1;
        for (int t=0;t<n;t++) {
            if (cuda_bf16(qkv,rows+t*2048,ref,8192,2048) ||
                cuda_bf16(z,rows+t*2048,ref+8192,4096,2048) ||
                memcmp(ref,block+t*12288,12288*sizeof(float))) return 1;
        }
    }
    CudaMixer plain={down,down+256*8192,up,x,mixed,scales};
    int bad=0;
    for (int n=1; n<=8 && !bad; n++) for (int join=0; join<=1; join++) {
        CudaOutput ops[]={{qkv,out,8192,2048},{z,out+n*8192,4096,2048},
                          {z,out+n*12288,32,2048},{z+2048,out+n*12320,32,2048}};
        if (cuda_hc_project(n,&plain,ops,4)) { bad=1; break; }
        memcpy(ref,out,n*12352*sizeof(float));
        m.join_qkvz=join;
        if (join) {
            // Interleave the two independent reference projections by token.
            for (int t=0; t<n; t++) {
                memcpy(ref+t*12288,out+t*8192,8192*sizeof(float));
                memcpy(ref+t*12288+8192,ops[1].out+t*4096,4096*sizeof(float));
            }
            if (n>1 && !cuda_hc_project(n,&m,ops,4)) { bad=1; break; }
            ops[1].out=out+8192;
            CudaMixer invalid=m;
            invalid.tiled_z=m.tiled_qkv;
            if (!cuda_hc_project(n,&invalid,ops,4)) { bad=1; break; }
        }
        memset(out,0xff,n*12352*sizeof(float));
        out[n*12352]=123;
        if (cuda_hc_project(n,&m,ops,4) || out[n*12352]!=123 ||
            memcmp(ref,out,n*12352*sizeof(float))) { bad=1; break; }
        // The CPU consumes the two small projections immediately. The
        // packed QKV and Z outputs belong to the stream until the wait.
        m.async_qkv=1;
        memset(out,0xff,n*12352*sizeof(float));
        if (cuda_hc_project(n,&m,ops,4)) { bad=1; break; }
        bad=memcmp(ref+n*12288,out+n*12288,n*64*sizeof(float))!=0;
        if (cuda_worker_wait() || bad || out[n*12352]!=123 ||
            memcmp(ref,out,n*12352*sizeof(float))) { bad=1; break; }
        m.async_qkv=0;
    }
    // Exercise every K stripe and head with unsaturated, token-dependent
    // gates. Each low activation is exactly zero or 128, so both paths
    // must produce the same mixed rows before any QKV rounding.
    down[0]=0;
    for (int i=1; i<256; i++) down[i*8192+1+i%8]=0x4400;
    for (int r=0; r<8; r++)
        for (int i=0; i<8; i++) x[r*8192+1+i]=r>=i;
    CudaMixer packed=plain;
    packed.tiled_up=m.tiled_up;
    packed.rows=out;
    for (int n=1; n<=8 && !bad; n++) {
        memset(out,0xff,n*2048*sizeof(float));
        out[n*2048]=123;
        if (cuda_hc_project(n,&plain,NULL,0) || cuda_hc_project(n,&packed,NULL,0) ||
            out[n*2048]!=123 || memcmp(mixed,out,n*2048*sizeof(float))) bad=1;
    }
    cuda_free_tiles(owner);
    free(base);
    return bad;
}

static int target_rope(void) {
    enum { SLOTS=EXPERT_BATCH+4 };
    static float q[EXPERT_BATCH*8192+1], k[EXPERT_BATCH*512+1], co[SLOTS*32], si[SLOTS*32];
    unsigned short qn[256], kn[256];
    for (int i=0; i<256; i++) {
        qn[i]=0x3c00+i;
        kn[i]=0xbf00-i;
    }
    for (int i=0; i<SLOTS*32; i++) {
        co[i]=cos(i*0.041);
        si[i]=sin(i*0.041);
    }
    AttentionLaunch launch;
    if (!cuda_qrope(24,q,k,qn,kn,co,si,0,23,&launch) ||
        !cuda_qrope(EXPERT_BATCH+1,q,k,qn,kn,co,si,0,SLOTS,&launch)) return 1;
    int lengths[]={1,2,3,4,5,6,7,8,9,15,23,24,48,72,95,96};
    for (int l=0; l<16; l++) {
        int n=lengths[l], slots=n<=8 ? 12 : SLOTS;
        for (int i=0; i<n*8192; i++) q[i]=(i%239-119)*0.013f;
        for (int i=0; i<n*512; i++) k[i]=(i%181-90)*0.021f;
        q[n*8192]=k[n*512]=17;
        int pos=22;
        if (cuda_qrope(n,q,k,qn,kn,co,si,pos,slots,&launch) || cuda_worker_wait() ||
            q[n*8192]!=17 || k[n*512]!=17) return 1;
        for (int r=0; r<n; r++) for (int h=0; h<18; h++) {
            int base=h<16 ? r*8192+h*512 : r*512+(h-16)*256;
            float *got=(h<16 ? q : k)+base;
            float x[256], ref[256];
            for (int i=0; i<256; i++)
                x[i]=h<16 ? ((base+i)%239-119)*0.013f : ((base+i)%181-90)*0.021f;
            cf_gemma_bf16(x,h<16 ? qn : kn,ref,256,1e-6f);
            for (int i=0; i<32; i++) {
                int j=(pos+r)%slots*32+i;
                float a=ref[i], b=ref[i+32];
                ref[i]=a*co[j]-b*si[j];
                ref[i+32]=a*si[j]+b*co[j];
            }
#ifdef __aarch64__
            if (memcmp(ref,got,sizeof(ref))) return 1;
#else
            for (int i=0; i<256; i++) if (different(got[i],ref[i])) return 1;
#endif
            if (h<16) for (int i=256; i<512; i++)
                if (got[i]!=((base+i)%239-119)*0.013f) return 1;
        }
    }
    return 0;
}

static int hc_down(void) {
    static unsigned short w[260*8192];
    float x[8*8192+1], low[8*256+1], inject[8*4+1], ref[260];
    CudaOutput ops[]={{w,low,256,8192},{w+256*8192,inject,4,8192}};
    for (int i=0; i<260*8192; i++) w[i]=0x3c00+(i%721);
    for (int i=0; i<=8*8192; i++) x[i]=(i%27-13)*0.03125f;
    // Adjacent starting addresses exercise both the paired and scalar loads.
    for (int n=1; n<=8; n++) for (int offset=0; offset<2; offset++) {
        const float *input=x+offset;
        low[n*256]=inject[n*4]=17;
        if (cuda_project_group(n,input,ops,2) || low[n*256]!=17 || inject[n*4]!=17) return 1;
        for (int r=0; r<n; r++) {
            if (cuda_bf16(w,input+r*8192,ref,260,8192) ||
                memcmp(low+r*256,ref,256*sizeof(float)) ||
                memcmp(inject+r*4,ref+256,4*sizeof(float))) return 1;
        }
        float out[8*2048+1], expected[8*2048], scales[8*4+1], activated[8*256];
        out[n*2048]=scales[n*4]=17;
        cf_hc_silu_row(low,activated,n*256,4);
        if (cuda_hc_mix(n,w,activated,input,expected) ||
            cuda_hc_block(n,w,w+256*8192,w,input,out,scales) ||
            memcmp(scales,inject,n*4*sizeof(float)) ||
            out[n*2048]!=17 || scales[n*4]!=17) return 1;
        for (int i=0; i<n*2048; i++) if (different(out[i],expected[i])) return 1;
        float direct[8*17], chained[8*17+1];
        CudaOutput group[]={{w,direct,13,2048},{w+13*2048,direct+13*n,4,2048}};
        if (cuda_project_group(n,out,group,2)) return 1;
        group[0].out=chained;
        group[1].out=chained+13*n;
        chained[17*n]=23;
        CudaMixer mixer={w,w+256*8192,w,input,cuda_mixed_rows(),scales};
        if (cuda_hc_project(n,&mixer,group,2) || memcmp(direct,chained,n*17*sizeof(float)) ||
            chained[17*n]!=23 || memcmp(scales,inject,n*4*sizeof(float))) return 1;
#ifdef __aarch64__
        // Recreate the CPU residual and BF16 normalization, then compare
        // all updated streams and the next mixer's two outputs exactly.
        float streams[8*8192+1], cpu[8*8192], norm[8*8192], block[8*2048];
        float residual_scales[32];
        for (int i=0; i<n*8192; i++) streams[i]=cpu[i]=(i%101-50)/61.0f;
        for (int i=0; i<n*2048; i++) block[i]=(i%113-56)/71.0f;
        for (int i=0; i<n*4; i++) {
            residual_scales[i]=(i-17)/3.7f;
            scales[i]=2.0f/(1.0f+expf(-residual_scales[i]*0.25f));
        }
        streams[n*8192]=17;
        for (int i=0; i<n; i++) {
            cf_hc_add(cpu+i*8192,block+i*2048,residual_scales+i*4);
            for (int j=0; j<8192; j+=2048)
                cf_gemma_bf16(cpu+i*8192+j,w+j,norm+i*8192+j,2048,1e-6f);
        }
        if (cuda_hc_block(n,w,w+256*8192,w,norm,expected,inject)) return 1;
        mixer.block=block;
        mixer.normalized=NULL;
        mixer.residual=streams;
        mixer.rows=out;
        if (!cuda_hc_project(n,&mixer,NULL,0)) return 1;
        mixer.norm=w;
        if (cuda_hc_project(n,&mixer,NULL,0) || streams[n*8192]!=17 ||
            memcmp(streams,cpu,n*8192*sizeof(float)) ||
            memcmp(out,expected,n*2048*sizeof(float)) ||
            memcmp(scales,inject,n*4*sizeof(float))) return 1;
#endif
        // An invalid consumer must fail before even the injection store.
        group[1].cols=256;
        scales[0]=42;
        if (!cuda_hc_project(n,&mixer,group,2) || scales[0]!=42) return 1;
    }
    // Compare the entire activated mixer with the same inputs shifted
    // by one float to force the single-channel fallback.
    float mixed[8*2048], shifted[8*2048], scales[8*4];
    for (int n=5; n<=8; n++) {
        for (int i=0; i<n*8192; i++) x[i]=(i*73%421-210)/159.0f;
        if (cuda_hc_block(n,w,w+256*8192,w,x,mixed,inject)) return 1;
        for (int i=n*8192; i>0; i--) x[i]=x[i-1];
        if (cuda_hc_block(n,w,w+256*8192,w,x+1,shifted,scales) ||
            memcmp(mixed,shifted,n*2048*sizeof(float)) ||
            memcmp(inject,scales,n*4*sizeof(float))) return 1;
    }
    return 0;
}

static int hc_mix(void) {
    static unsigned short w[8192*256];
    float low[8*256], x[8*8192], gates[8192], ref[2048], out[8*2048+1];
    for (int i=0; i<8192*256; i++) w[i]=0x3c00+(i%721);
    for (int i=0; i<8*8192; i++) x[i]=(i%27-13)*0.03125f;
    for (int i=0; i<8*256; i++) low[i]=(i%37-18)*0.125f;
    for (int n=1; n<=8; n++) {
        out[n*2048]=17;
        if (cuda_hc_mix(n,w,low,x,out) || out[n*2048]!=17) return 1;
        for (int r=0; r<n; r++) {
            if (cuda_bf16(w,low+r*256,gates,8192,256)) return 1;
            cf_hc_gate_mix(x+r*8192,gates,ref,2048);
            for (int i=0; i<2048; i++) if (different(out[2048*r+i],ref[i])) return 1;
        }
    }
    return 0;
}

static void copy_matrix(PackedBatch *dst,int to,const PackedBatch *src,int from) {
    dst->weights[to]=src->weights[from];
    dst->scales[to]=src->scales[from];
    dst->factors[to]=src->factors[from];
}

// Copy back only in this test. Production consumes the device pointers
// in the expert grids without materializing these arrays on the host.
static int router(void) {
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    int (*download)(void *,unsigned long,size_t)=lib ? dlsym(lib,"cuMemcpyDtoH_v2") : NULL;
    if (!download || !cuda_routing()) return 1;
    static unsigned short w[512*2048], shared[2048];
    static float x[8*2048];
    for (int i=0; i<512; i++) w[2048*i+i]=0x3f80;
    shared[0]=0x3f80;
    for (int t=0; t<8; t++) for (int i=0; i<512; i++)
        x[2048*t+i]=t ? ((i*11+t*7)%29-14)/4.0f : 0;
    CudaRoutes r;
    if (!cuda_route_project(1,NULL,x,w,7,shared,w,w,0,&r) ||
        !cuda_route_project(1,NULL,x,w,257,shared,w,w,0,&r) ||
        !cuda_route_project(1,NULL,x,w,8,shared,w,w,101,&r)) return 1;
    int pct[]={0,50,51,75,76,82,99,0};
    for (int n=1; n<=8; n++) {
        int count=n==8 ? 256 : 8+(n-1)*31;
        if (cuda_route_project(n,NULL,x,w,count,shared,w,w,pct[n-1],&r)) return 1;
        float weights[64], hidden[8*512], gate[8];
        if (download(weights,(unsigned long)r.weights,n*8*sizeof(float)) ||
            download(hidden,(unsigned long)r.hidden,n*512*sizeof(float)) ||
            download(gate,(unsigned long)r.gate,n*sizeof(float))) return 1;
        for (int t=0; t<n; t++) {
            int top[8];
            float ref[8], *row=x+2048*t;
            int k=select_experts(pct[n-1],count,row,top,ref);
            if (r.widths[t]!=k || !k || different(gate[t],1.0/(1.0+exp(-row[0])))) return 1;
            for (int i=0; i<k; i++)
                if (r.ids[t*8+i]!=top[i] || different(weights[t*8+i],ref[i])) return 1;
            for (int i=0; i<512; i++) {
                float v=row[i];
                if (different(hidden[t*512+i],v*v/(1+exp(-v)))) return 1;
            }
        }
    }
    w[0]=0x7fc0;
    if (!cuda_route_project(1,NULL,x,w,256,shared,w,w,0,&r)) return 1;
    dlclose(lib);
    puts("CUDA top eight, adaptive widths, shared gate and SwiGLU matched host references");
    return 0;
}

static int experts(void) {
    PackedBatch first, down;
    unsigned char *w=malloc(24*524288), *s=malloc(24*65536);
    if (!w || !s) return 1;
    for (int i=0; i<24; i++) {
        PackedBatch *p=i<16 ? &first : &down;
        int k=i%16;
        p->weights[k]=w+524288*i;
        p->scales[k]=s+65536*i;
        p->factors[k]=(i+1)*0.00025f;
        for (int j=0; j<524288; j++) w[524288*i+j]=(i*3+j*13+j/23)%256;
        for (int j=0; j<65536; j++) s[65536*i+j]=(i+j)%65;
    }
    float x[2048], out[8*2048], ref[2048], hidden[512], gate[512], up[512];
    for (int j=0; j<2048; j++) x[j]=(j%37-18)*0.0625f;
    if (cuda_experts(1,&first,&down,x,out)) return 1;
    // The aligned pair loads and shifted scalar path must agree bit for bit.
    float extra[2050], shifted_out[8*2048];
    for (int shift=0; shift<2; shift++) {
        memcpy(extra+shift,x,sizeof(x));
        if (cuda_experts(1,&first,&down,extra+shift,shifted_out) ||
            memcmp(out,shifted_out,sizeof(out))) return 1;
    }
    for (int i=0; i<8; i++) {
        int a=2*i, b=a+1;
        if (qwen4_nvfp4(first.weights[a],first.scales[a],first.factors[a],x,gate,512,2048) ||
            qwen4_nvfp4(first.weights[b],first.scales[b],first.factors[b],x,up,512,2048)) return 1;
        for (int j=0; j<512; j++) hidden[j]=gate[j]*up[j]/(1+exp(-gate[j]));
        if (qwen4_nvfp4(down.weights[i],down.scales[i],down.factors[i],hidden,ref,2048,512)) return 1;
        for (int j=0; j<2048; j++) if (different(out[2048*i+j],ref[j])) return 1;
    }
    // Opposite 6*x products cancel except for the odd product's rounding.
    // Fusing the other term reverses the sign. Use a single live channel
    // through up, SiLU and down so the sign survives the entire kernel.
    unsigned char *probe=calloc(3,524288), *one=malloc(65536);
    if (!probe || !one) return 1;
    memset(one,0x38,65536);
    probe[0]=0x7f;
    probe[524288+1]=probe[2*524288]=2;
    // Neighboring down channels share the input, with separate packed
    // weights and scales. Include the last pair of the expert.
    probe[2*524288+256]=10;
    probe[2*524288+2047*256]=4;
    one[2047*32]=0x40;
    PackedBatch test=first, last=down;
    test.weights[0]=probe;
    test.weights[1]=probe+524288;
    last.weights[0]=probe+2*524288;
    test.scales[0]=test.scales[1]=last.scales[0]=one;
    test.factors[0]=test.factors[1]=last.factors[0]=1;
    float cancel[2048]={1.00000011920928955078125f,1.00000011920928955078125f,1};
    if (cuda_experts(1,&test,&last,cancel,out) || !(out[0]>1.19e-7f && out[0]<1.20e-7f)) return 1;
    if (out[1]!=-out[0] || out[2046]!=0 || out[2047]!=4*out[0]) return 1;
    free(probe);
    free(one);
    // Cover every finite nonnegative E4M3 scale. On Thor the grouped
    // kernels convert the bytes directly and serial uses the FP32 table.
    for (int i=0; i<24*65536; i++) s[i]=i%127;
    int ids[8*8];
    // Rotate the experts and vary the activation for every token.
    float storage[8*2048+1], batch[8*8*2048+1], serial[8*8*2048];
    float *inputs=storage+(((unsigned long)storage&7)!=0);
    for (int t=0; t<8; t++) {
        for (int j=0; j<2048; j++) inputs[t*2048+j]=x[(j+17*t)%2048];
        PackedBatch pair, proj;
        for (int k=0; k<8; k++) {
            int id=(k+t)%8;
            ids[t*8+k]=id;
            for (int i=0; i<2; i++) {
                int slot=2*k+i;
                copy_matrix(&pair,slot,&first,2*id+i);
                copy_matrix(&first,16*t+slot,&pair,slot);
            }
            copy_matrix(&proj,k,&down,id);
            copy_matrix(&down,8*t+k,&proj,k);
        }
        if (cuda_experts(1,&pair,&proj,inputs+t*2048,serial+t*8*2048)) return 1;
    }
    if (!cuda_experts(0,&first,&down,inputs,batch) ||
        !cuda_experts(EXPERT_ROWS+1,&first,&down,inputs,batch)) return 1;
    for (int n=2; n<=8; n++) {
        int end=n*8*2048;
        batch[end]=123;
        if (cuda_experts(n,&first,&down,inputs,batch) || batch[end]!=123 ||
            memcmp(batch,serial,end*sizeof(float))) return 1;
    }
    float weights[64], gates[8], out_mix[8*2048+1];
    for (int i=0; i<64; i++) weights[i]=(i+1)/33.0f;
    for (int i=0; i<8; i++) gates[i]=(i+1)/7.0f;
    static unsigned short shared[2048*512];
    float shared_out[8*2048];
    for (int i=0; i<2048*512; i++) shared[i]=0x3b00+(i%321);
    for (int t=0; t<8; t++)
        if (cuda_bf16(shared,inputs+t*512,shared_out+t*2048,2048,512)) return 1;
    ExpertMix mix={weights,inputs,gates,out_mix,NULL,NULL,NULL,NULL};
    if (!cuda_expert_mix(1,&first,&down,inputs,batch,&mix)) return 1;
    mix.shared_weights=shared;
    mix.ids=ids;
    ids[1]=256;
    if (!cuda_expert_mix(2,&first,&down,inputs,batch,&mix)) return 1;
    ids[1]=1;
    for (int n=1; n<=8; n++) {
        // The aligned grouped grid writes four down channels per warp.
        // Poison earlier outputs so a missing second pair cannot pass.
        int end=n*8*2048;
        memset(batch,0xff,end*sizeof(float));
        batch[end]=123;
        out_mix[n*2048]=17;
        if (cuda_expert_mix(n,&first,&down,inputs,batch,&mix) || out_mix[n*2048]!=17 ||
            batch[end]!=123 || memcmp(batch,serial,end*sizeof(float))) return 1;
        for (int i=0; i<n*2048; i++) {
            int t=i/2048;
            float expected=0;
            for (int k=0; k<8; k++) expected+=weights[t*8+k]*serial[(t*8+k)*2048+i%2048];
            expected+=gates[t]*shared_out[i];
            if (different(out_mix[i],expected)) return 1;
        }
    }
    // Fill all 256 pending groups. Repeat the first 64 IDs four more
    // times to force new leaders beyond slot 255, then vary widths.
    // Only leaders have valid weights. The last follower encodes 768.
    {
        static float wide_input[EXPERT_BATCH*2048+1], result[EXPERT_BATCH*2048+1], routed[EXPERT_BATCH*8*2048+1];
        float *all=wide_input+(((unsigned long)wide_input&7)!=0);
        float scores[EXPERT_BATCH*8], gate[EXPERT_BATCH];
        int ranks[EXPERT_BATCH*8], widths[EXPERT_BATCH];
        PackedBatch a={0}, b={0};
        ExpertLaunch plan;
        ExpertMix wide={scores,all,gate,result,shared,widths};
        wide.ids=ranks;
        for (int t=0;t<EXPERT_BATCH;t++) {
            widths[t]=t<64 ? 8 : 4+2*(t%3);
            gate[t]=gates[t%8];
            memcpy(all+t*2048,inputs+t%8*2048,2048*sizeof(float));
            for (int k=0;k<8;k++) {
                int slot=t*8+k;
                ranks[slot]=k<widths[t] ? slot%(t>=32 && t<64 ? 64 : 256) : -1;
                scores[slot]=weights[slot%64];
                routed[slot*2048]=123;
            }
        }
        if (!cuda_expert_plan(EXPERT_BATCH,all+1,&wide,&plan) ||
            cuda_expert_plan(23,all,&wide,&plan) || plan.groups!=23*8 ||
            cuda_expert_plan(EXPERT_BATCH-1,all,&wide,&plan) ||
            (plan.widths[EXPERT_TILES-1]>>28) ||
            !cuda_expert_plan(EXPERT_BATCH+1,all,&wide,&plan) ||
            cuda_expert_plan(EXPERT_BATCH,all,&wide,&plan) || plan.groups!=256+64) return 1;
        for (int i=0;i<plan.groups;i++) {
            int j=plan.routes[i]&65535, src=j%64;
            copy_matrix(&a,2*j,&first,2*src);
            copy_matrix(&a,2*j+1,&first,2*src+1);
            copy_matrix(&b,j,&down,src);
        }
        // A shifted shared input selects the one-channel prompt grid.
        // Both layouts must retain the original router slots and widths.
        for (int shift=0; shift<=1; shift++) {
            wide.hidden=all+shift;
            routed[EXPERT_BATCH*8*2048]=result[EXPERT_BATCH*2048]=123;
            if (cuda_expert_launch(EXPERT_BATCH,&a,&b,all,routed,&wide,&plan) ||
                routed[EXPERT_BATCH*8*2048]!=123 || result[EXPERT_BATCH*2048]!=123) return 1;
            for (int t=0;t<EXPERT_BATCH;t++) {
                int src=t%8;
                for (int k=0;k<8;k++) {
                    float *v=routed+(t*8+k)*2048;
                    if (k>=widths[t] ? v[0]!=123 :
                        memcmp(v,serial+(src*8+k)*2048,2048*sizeof(float))) return 1;
                }
                if (cuda_bf16(shared,wide.hidden+t*512,ref,2048,512)) return 1;
                for (int i=0;i<2048;i++) {
                    float expected=0;
                    for (int k=0;k<widths[t];k++)
                        expected+=scores[t*8+k]*serial[(src*8+k)*2048+i];
                    if (different(result[t*2048+i],expected+gate[t]*ref[i])) return 1;
                }
            }
        }
    }
    // Eight occurrences per ID split into two groups. Leave every
    // follower descriptor null and verify all 64 routed outputs.
    ExpertLaunch plan;
    PackedBatch leaders={0}, projections={0};
    if (cuda_expert_plan(8,inputs+1,&mix,&plan) || plan.groups ||
        cuda_expert_plan(8,inputs,&mix,&plan) || plan.groups!=16) return 1;
    for (int g=0; g<plan.groups; g++) {
        int j=plan.routes[g]&65535;
        if (j/8!=4*(g/8)) return 1;
        copy_matrix(&leaders,2*j,&first,2*j);
        copy_matrix(&leaders,2*j+1,&first,2*j+1);
        copy_matrix(&projections,j,&down,j);
    }
    memset(batch,0xff,sizeof(serial));
    if (cuda_expert_launch(8,&leaders,&projections,inputs,batch,&mix,&plan) ||
        memcmp(batch,serial,sizeof(serial))) return 1;
    // Signed E4M3 values are invalid as NVFP4 scales. Poison one
    // scale per down channel and check that all invalid codes give NaN.
    unsigned char *scales=s+16*65536;
    for (int i=0; i<129; i++) scales[32*i]=127+i;
    if (cuda_expert_mix(2,&first,&down,inputs,batch,&mix)) return 1;
    for (int i=0; i<129; i++) {
        if (!isnan(batch[i])) return 1;
        scales[32*i]=(16*65536+32*i)%127;
    }
    // Exercise one to four matches in one launch, including the last
    // slot in the high byte. Distinct IDs may share a test matrix.
    int distinct[64];
    for (int i=0; i<64; i++) distinct[i]=255-i;
    mix.ids=distinct;
    for (int i=0; i<2; i++) {
        memset(batch,0,sizeof(batch));
        if (cuda_expert_mix(8,&first,&down,inputs,batch,&mix) ||
            memcmp(batch,serial,sizeof(serial))) return 1;
        for (int j=0; j<64; j++) {
            int id=ids[j];
            if (j/8>=7-(id+1)%4) distinct[j]=id;
        }
    }
    mix.ids=ids;
    // Poison unused views. Rejected ranks must neither load a pointer nor
    // write the routed scratch slot. Each row makes an independent decision.
    int widths[8]={4,6,8,4,8,4,6,5};
    mix.widths=widths;
    if (!cuda_expert_mix(8,&first,&down,inputs,batch,&mix)) return 1;
    widths[7]=8;
    for (int t=0; t<8; t++) {
        for (int k=widths[t]; k<8; k++) {
            int j=t*8+k;
            first.weights[j*2]=first.weights[j*2+1]=down.weights[j]=NULL;
            batch[j*2048]=123;
            ids[j]=-1;
        }
    }
    if (cuda_expert_mix(8,&first,&down,inputs,batch,&mix)) return 1;
    for (int t=0; t<8; t++) {
        for (int k=widths[t]; k<8; k++) if (batch[(t*8+k)*2048]!=123) return 1;
        for (int i=0; i<2048; i++) {
            float expected=0;
            for (int k=0; k<widths[t]; k++) expected+=weights[t*8+k]*serial[(t*8+k)*2048+i];
            expected+=gates[t]*shared_out[t*2048+i];
            if (different(out_mix[t*2048+i],expected)) return 1;
        }
    }
    float device_mix[8*2048];
    mix.out=device_mix;
    if (cuda_expert_mix(8,&first,&down,inputs,NULL,&mix) ||
        memcmp(device_mix,out_mix,sizeof(device_mix)) ||
        !cuda_expert_mix(8,&first,&down,inputs,NULL,NULL)) return 1;
    ExpertLaunch pending;
    mix.launch=&pending;
    mix.out=device_mix;
    if (cuda_expert_mix(8,&first,&down,inputs,NULL,&mix) || cuda_worker_wait() ||
        memcmp(device_mix,out_mix,8*2048*sizeof(float))) return 1;
    mix.launch=NULL;
    // Prepare the shared activation separately and during the CUDA work.
    float activated[8*512], before[8*512];
    memcpy(before,inputs,sizeof(before));
    memcpy(activated,before,sizeof(activated));
    cf_swiglu(activated,inputs+4096,8*512);
    mix.hidden=activated;
    mix.out=out_mix;
    if (cuda_expert_mix(8,&first,&down,inputs,NULL,&mix)) return 1;
    mix.hidden=before;
    mix.out=device_mix;
    mix.activate=cf_swiglu;
    if (!cuda_expert_mix(8,&first,&down,inputs,NULL,&mix)) return 1;
    mix.up=inputs+4096;
    if (cuda_expert_mix(8,&first,&down,inputs,NULL,&mix) ||
        memcmp(activated,before,sizeof(activated)) ||
        memcmp(device_mix,out_mix,sizeof(device_mix))) return 1;
    free(s);
    free(w);
    return 0;
}

extern void cf_delta_conv(float *,const float *,float *);

static int convolution(void) {
    static float state[524288], history[8192*3], cpu[8192*3];
    static float packed[8*8192], ref[8*8192], filter[8192*4];
    static float gate[8*4096], out[8*4096], alpha[8*32], beta[8*32], norm[128];
    static float joined[8*12288], joined_out[8*4096], joined_state[524288], joined_history[8192*3];
    static unsigned short w[8192*4];
    static float device_state[524288];
    float result[8*8+1], expected[8], device[8*8];
    CudaOutput direct={w,device,8,4096};
    CudaOutput proj={w,result,8,4096};
    for (int i=0; i<8*32; i++) {
        alpha[i]=0.5f+(i%32)*0.01f;
        beta[i]=0.25f+(i%11)*0.05f;
        if (i<128) norm[i]=1.0f;
    }
    for (int i=0; i<8192*4; i++) {
        w[i]=(i%2 ? 0x3e00 : 0xbe00)+i%421;
        unsigned bits=(unsigned)w[i]<<16;
        memcpy(filter+i,&bits,4);
    }
    for (int n=1; n<=8; n++) {
        for (int i=0; i<n*8192; i++) packed[i]=ref[i]=((i+13*n)%59-29)*0.03125f;
        for (int i=0; i<n*4096; i++) gate[i]=(i%17-8)*0.125f;
        for (int t=0; t<n; t++) {
            memcpy(joined+t*12288,packed+t*8192,8192*sizeof(float));
            memcpy(joined+t*12288+8192,gate+t*4096,4096*sizeof(float));
        }
        for (int t=0; t<n; t++) cf_delta_conv(ref+t*8192,filter,cpu);
        result[n*8]=123;
        if (cuda_delta(n,packed,w,history,state,alpha,beta,gate,norm,out,NULL,&proj,NULL) ||
            result[n*8]!=123 ||
            memcmp(history,cpu,sizeof(cpu))) return 1;
        for (int i=0; i<n*8192; i++) if (different(packed[i],ref[i])) return 1;
        AttentionLaunch pending;
        if (cuda_delta(n,joined,w,joined_history,joined_state,alpha,beta,NULL,norm,joined_out,NULL,NULL,&pending) ||
            cuda_worker_wait() || memcmp(joined_out,out,n*4096*sizeof(float)) ||
            memcmp(joined_history,history,sizeof(history)) || memcmp(joined_state,state,sizeof(state))) return 1;
        for (int t=0; t<n; t++)
            if (memcmp(joined+t*12288,packed+t*8192,8192*sizeof(float)) ||
                memcmp(joined+t*12288+8192,gate+t*4096,4096*sizeof(float))) return 1;
        if (cuda_delta(n,packed,NULL,NULL,device_state,alpha,beta,gate,norm,NULL,NULL,&direct,&pending) ||
            cuda_worker_wait() ||
            memcmp(device,result,n*8*sizeof(float)) || memcmp(device_state,state,sizeof(state)) ||
            !cuda_delta(n,packed,NULL,NULL,device_state,alpha,beta,gate,norm,NULL,NULL,NULL,NULL)) return 1;
        for (int t=0; t<n; t++)
            if (cuda_bf16(w,out+t*4096,expected,8,4096) ||
                memcmp(result+t*8,expected,sizeof(expected))) return 1;
    }
    return 0;
}

static int delta(void) {
    float *state=calloc(524288,4), *cpu=calloc(524288,4);
    if (!state || !cpu) return 1;
    float packed[8192], gate[4096], decay[32], beta[32], norm[128], y[4096], z[4096];
    for (int h=0; h<32; h++) {
        decay[h]=0.5f+h/64.0f;
        beta[h]=0.25f+h/64.0f;
    }
    for (int i=0; i<128; i++) norm[i]=(i%13-6)*0.125f;
    for (int t=0; t<4; t++) {
        for (int i=0; i<8192; i++) packed[i]=((i+13*t)%59-29)*0.03125f;
        for (int i=0; i<4096; i++) gate[i]=((i+7*t)%17-8)*0.125f;
        if (cuda_delta(1,packed,NULL,NULL,state,decay,beta,gate,norm,y,NULL,NULL,NULL)) return 1;
        for (int h=0; h<32; h++) {
            float *q=packed+(h/2)*128;
            cf_delta_head(q,q+2048,packed+4096+h*128,gate+h*128,norm,
                          cpu+h*16384,z+h*128,decay[h],beta[h]);
        }
        for (int i=0; i<4096; i++) if (different(y[i],z[i])) return 1;
        for (int i=0; i<524288; i++) if (different(state[i],cpu[i])) return 1;
    }
    free(cpu);
    free(state);
    return 0;
}

static int draft_mlp(void) {
    static unsigned short w[6144*2048+512];
    static float x[8*2048+1], a[8*6144], b[8*6144], ref[8*2048];
    static float base[4*2048], coeff[8*512+1], residual[8*2048+1], filtered[8*2048];
    CudaDraftFilter filter={w,base,coeff,residual};
    for (int i=0; i<6144*2048+512; i++) w[i]=0x3a00+(i*37)%1021+(i%3 ? 0 : 32768);
    for (int i=0; i<4*2048; i++) base[i]=(i%23-11)*0.041f;
    CudaOutput ops[]={{w,a,6144,2048},{w+256,b,6144,2048}};
    CudaOutput down={w+512,ref,2048,6144};
    for (int n=1; n<=8; n++) {
        for (int i=0; i<n*2048; i++) x[i]=((i*23+i/17)%71-35)*0.0625f;
        x[n*2048]=42;
        if (cuda_project_group(n,x,ops,2)) return 1;
        cf_swiglu(a,b,n*6144);
        if (cuda_project_group(n,a,&down,1) || cuda_draft_mlp(n,x,w,w+256,w+512,NULL) ||
            x[n*2048]!=42) return 1;
        for (int i=0; i<n*2048; i++) if (different(x[i],ref[i])) return 1;
        // Use the unfiltered CUDA MLP between two independent host
        // convolutions so that only the filter schedule changes.
        for (int i=0; i<n*2048; i++) {
            filtered[i]=x[i]=((i*23+i/17)%71-35)*0.0625f;
            ref[i]=residual[i]=(i%13-6)*0.015f;
        }
        CudaOutput projection={w,coeff,512,2048};
        if (cuda_project_group(n,x,&projection,1)) return 1;
        for (int side=0; side<2; side++) {
            for (int i=n*2048-1; i>=0; i--) {
                int j=side*4096+i%2048, k=i/2048*512+side*256+i%2048/16;
                float v=(base[j]+coeff[k])*filtered[i];
                if (i>=2048) v+=(base[j+2048]+coeff[k+128])*filtered[i-2048];
                if (side) ref[i]+=v;
                else filtered[i]=v;
            }
            if (!side && cuda_draft_mlp(n,filtered,w,w+256,w+512,NULL)) return 1;
        }
        memset(coeff,0xff,n*512*sizeof(float));
        coeff[n*512]=residual[n*2048]=42;
        if (cuda_draft_mlp(n,x,w,w+256,w+512,&filter) ||
            coeff[n*512]!=42 || residual[n*2048]!=42 || memcmp(ref,residual,n*2048*sizeof(float))) return 1;
    }
    return !cuda_draft_mlp(0,x,w,w,w,NULL) || !cuda_draft_mlp(9,x,w,w,w,NULL) ||
           !cuda_draft_mlp(4,x,w,w,NULL,NULL);
}

static int draft_attention(void) {
    static float keys[DRAFT_CAPACITY*256], values[DRAFT_CAPACITY*256];
    static float queries[8*2048], out[8*2048+1], ref[2048];
    static unsigned short w[9*2048];
    float projected[8*9+1], serial[9];
    CudaOutput projection={w,projected,9,2048};
    for (int i=0; i<9*2048; i++) w[i]=0x3c00+(i%421);
    for (int i=0; i<8*2048; i++) queries[i]=((i*23+i/17)%71-35)*0.0625f;
    for (int i=0; i<DRAFT_CAPACITY*256; i++) {
        keys[i]=((i*37+i/11)%97-48)*0.03125f;
        values[i]=((i*13+i/19)%89-44)*0.015625f;
    }
    int starts[]={0,1,3,28,DRAFT_WINDOW-4,DRAFT_CAPACITY-3,1048568,0};
    for (int n=1; n<=8; n++) {
        int pos=starts[n-1];
        out[n*2048]=projected[n*9]=42;
        if (cuda_draft_attention(n,pos,queries,keys,values,out,&projection,NULL) ||
            out[n*2048]!=42 || projected[n*9]!=42) return 1;
        float device[8*9];
        CudaOutput direct={w,device,9,2048};
        if (cuda_draft_attention(n,pos,queries,keys,values,NULL,&direct,NULL) ||
            memcmp(device,projected,n*9*sizeof(float))) return 1;
        for (int r=0; r<n; r++) {
            qwen4_draft_row(pos+r,queries+r*2048,keys,values,ref);
            for (int j=0; j<2048; j++)
                if (different(out[r*2048+j],ref[j])) {
                    fprintf(stderr,"draft attention mismatch at position %d channel %d: %g vs %g\n",
                            pos+r,j,(double)out[r*2048+j],(double)ref[j]);
                    return 1;
                }
            if (cuda_bf16(w,out+r*2048,serial,9,2048) ||
                memcmp(projected+r*9,serial,sizeof(serial))) return 1;
        }
    }
    return !cuda_draft_attention(1,0,queries,keys,values,NULL,NULL,NULL) ||
           !cuda_draft_attention(9,0,queries,keys,values,out,NULL,NULL) ||
           !cuda_draft_attention(1,-1,queries,keys,values,out,NULL,NULL);
}

static double micros(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e6+t.tv_nsec/1000.;
}

static int mtp_bank(int down,int bench) {
    int rows=down ? 2048 : 1024, cols=down ? 512 : 2048;
    int top[8]={7,3,4,0,6,5,1,2};
    float x[8192], actual[8*2048+1], ref[8*2048];
    unsigned short *w=malloc(8*rows*cols*sizeof(*w));
    if (!w) return 1;
    for (int i=0; i<8*rows*cols; i++) w[i]=0x3c00+(i%431);
    for (int i=0; i<8192; i++) x[i]=(i%41-20)*0.125f;
    CudaOutput ops[8];
    for (int i=0; i<8; i++) ops[i]=(CudaOutput){w+top[i]*rows*cols,ref+i*rows,rows,cols};
    actual[8*rows]=-123;
    double elapsed[2]={0};
    int reps=bench ? 64 : 1;
    for (int r=0; r<reps; r++) {
        for (int j=0; j<2; j++) {
            int grouped=(r+j)%2;
            double start=micros();
            if (grouped) {
                if (cuda_mtp_bank(w,x,actual,top,down)) return 1;
            } else if (down) {
                for (int i=0; i<8; i++)
                    if (cuda_bf16(ops[i].weights,x+i*1024,ops[i].out,rows,cols)) return 1;
            } else if (cuda_project_group(1,x,ops,8)) return 1;
            elapsed[grouped]+=micros()-start;
        }
    }
    if (bench) printf("MTP %dx%d separate=%.1f us grouped=%.1f us\n",
                      rows,cols,elapsed[0]/reps,elapsed[1]/reps);
    top[7]=256;
    int bad=actual[8*rows]!=-123 || memcmp(actual,ref,8*rows*sizeof(float)) ||
            !cuda_mtp_bank(w,x,actual,top,down);
    free(w);
    return bad;
}

static int head(int vocab,int n,int bench) {
    unsigned short *w=calloc((long)vocab*2048,2);
    float *scores=malloc((long)vocab*n*sizeof(float));
    float x[HEAD_ROWS*2048]={0}, peaks[HEAD_ROWS*HEAD_PARTS];
    int best[HEAD_ROWS], ref[HEAD_ROWS], hints[HEAD_ROWS*HEAD_HINTS];
    if (!w || !scores) return 1;
    for (int i=0; i<vocab; i++) w[i*2048]=0xbf80;
    // Both signs and equal maxima in different lanes and slices.
    w[29*2048]=w[32*2048]=w[519*2048]=w[(vocab-1)*2048]=0x4000;
    for (int i=0; i<n; i++) x[i*2048]=i==1 ? -1 : (i==2 ? 0 : 1);
    CudaOutput projection={w,scores,vocab,2048};
    double elapsed[2]={0};
    int reps=bench ? 16 : 1;
    for (int r=0; r<reps; r++) {
        for (int j=0; j<2; j++) {
            int device=(r+j)%2;
            double start=micros();
            if (device) {
                if (cuda_head(n,w,x,vocab,scores,best,peaks,NULL,bench ? NULL : hints)) return 1;
            } else {
                if (cuda_project_group(n,x,&projection,1)) return 1;
                for (int t=0; t<n; t++) {
                    float *p=scores+t*vocab;
                    int id=0;
                    for (int i=0; i<vocab; i++) {
                        if (!(p[i]>-1e20f && p[i]<1e20f)) return 1;
                        if (p[i]>p[id]) id=i;
                    }
                    ref[t]=id;
                }
            }
            elapsed[device]+=micros()-start;
        }
    }
    if (bench) printf("head rows=%d vocab=%d CPU scan=%.1f us CUDA scan=%.1f us\n",
                      n,vocab,elapsed[0]/reps,elapsed[1]/reps);
    for (int r=0; r<n; r++) {
        if (best[r]!=ref[r] || best[r]!=(x[r*2048]>0 ? 29 : 0)) return 1;
        for (int i=0; i<vocab; i+=HEAD_SLICE) {
            float high=scores[r*vocab+i];
            for (int k=i+1; k<i+HEAD_SLICE && k<vocab; k++)
                if (scores[r*vocab+k]>high) high=scores[r*vocab+k];
            if (peaks[r*HEAD_PARTS+i/HEAD_SLICE]!=high) return 1;
        }
    }
    // Drop the second page and keep an incomplete final one. Each
    // compact row must match its original logit, including batch tails.
    if (!bench) {
        for (int r=0; r<n; r++) {
            int used[HEAD_PARTS]={0};
            for (int j=0; j<HEAD_HINTS; j++) {
                int id=-1;
                for (int i=0; i<vocab; i++) {
                    if (used[i/HEAD_SLICE]) continue;
                    if (id<0 || scores[r*vocab+i]>scores[r*vocab+id]) id=i;
                }
                if (hints[r*HEAD_HINTS+j]!=id) return 1;
                if (id>=0) used[id/HEAD_SLICE]=1;
            }
        }
        int pages[HEAD_PARTS*4]={0};
        int rows=vocab-128;
        for (int i=1; i*128<rows; i++) pages[i]=i+1;
        float *compact=malloc(n*rows*sizeof(float));
        if (!compact || cuda_head(n,w,x,rows,compact,best,NULL,pages,NULL)) return 1;
        for (int r=0;r<n;r++) {
            if (best[r]!=ref[r]) return 1;
            for (int j=0;j<rows;j++)
                if (compact[r*rows+j]!=scores[r*vocab+j+(j>=128 ? 128 : 0)]) return 1;
        }
        free(compact);
    }
    w[(vocab-1)*2048]=0x7fc0;
    int bad=!cuda_head(n,w,x,vocab,scores,best,NULL,NULL,NULL);
    free(scores);
    free(w);
    return bad;
}

extern float cf_dot(const float *,const float *,int);
static int block_delta(void) {
    enum { W=8192 };
    static DeltaState state, saved;
    static float x[8*W], v[8*W], z[8*4096], filter[7*W], norm[128], cal[64], out[8*4096];
    static unsigned short a[128], b[2], base[256], merged[256];
    for (int i=0;i<128;i++) a[i]=0x3f80;
    b[0]=0x4000;
    b[1]=0xbf80;
    if (cuda_bd_start() || cuda_bd_merge(base,a,b,merged,2,128,1,0)) return 1;
    for (int i=0;i<256;i++) if (merged[i]!=b[i/128]) return 1;
    static unsigned short low[128*256],high[32*128+1],zero[32*256],product[32*256];
    for (int i=0;i<128*256;i++) low[i]=0x3f00+(i%249);
    for (int i=0;i<32;i++) high[1+i*128+((31-i)*7)%128]=0x3f80;
    if (cuda_bd_merge(zero,low,high+1,product,32,256,128,0)) return 1;
    for (int i=0;i<32;i++)
        if (memcmp(product+i*256,low+((31-i)*7)%128*256,512)) return 1;
    if (cuda_bd_merge(zero,low,high+1,product,32,256,128,1)) return 1;
    for (int i=0;i<32;i++) for (int j=0;j<256;j++) {
        int index=(i/16*32+j/8)*128+(i%16)*8+j%8;
        if (product[index]!=low[((31-i)*7)%128*256+j]) return 1;
    }
    for (int i=0;i<8*W;i++) x[i]=(i%41-20)*.03f;
    for (int i=0;i<7*W;i++) filter[i]=(i%17-8)*.04f;
    for (int i=0;i<8*4096;i++) z[i]=(i%23-11)*.03f;
    for (int i=0;i<128;i++) norm[i]=1+i*.001f;
    for (int i=0;i<64;i++) cal[i]=(i-12)*.1f;
    for (int i=0;i<MATRIX_FLOATS;i++) state.memory[i]=(i%37-18)*.04f;
    for (int i=0;i<HISTORY_FLOATS;i++) state.history[i]=(i%31-15)*.01f;
    memcpy(&saved,&state,sizeof(state));
    for (int n=4;n<=8;n+=4) {
        AttentionLaunch queued;
        float scales[32];
        for (int i=0;i<32;i++) scales[i]=i-12;
        if (cuda_bd_delta(n,x,z,&state,filter,cal,norm,scales,out,NULL,n==8 ? &queued : NULL) ||
            (n==8 && cuda_worker_wait()) ||
            memcmp(&state,&saved,sizeof(state))) return 1;
        for (int i=0;i<32;i++) if (different(scales[i],i<4*n ? 2/(1+exp(-.25*(i-12))) : i-12)) return 1;
        for (int t=0;t<n;t++) for (int c=0;c<W;c++) {
            double u=0;
            for (int j=-3;j<=3 && t+j<n;j++)
                u+=filter[(j+3)*W+c]*(t+j<0 ? state.history[c*3+t+j+3] : x[(t+j)*W+c]);
            v[t*W+c]=u/(1+exp(-u));
        }
        for (int t=0;t<n;t++) for (int h=0;h<32;h++) {
            double p[8],ref[128],hist=exp(cal[h]),sum=hist,ss=0;
            float *q=v+W*t+(h/2)*128;
            double qs=1/sqrt(cf_dot(q,q,128)+1e-6);
            for (int j=0;j<n;j++) {
                float *k=v+W*j+2048+(h/2)*128;
                p[j]=exp(cf_dot(q,k,128)*qs*cal[h+32]/sqrt(cf_dot(k,k,128)+1e-6));
                sum+=p[j];
            }
            for (int c=0;c<128;c++) {
                int row=h*128+c;
                double u=hist*cf_dot(q,state.memory+row*128,128)*qs/sqrt(128.);
                for (int j=0;j<n;j++) u+=p[j]*v[W*j+4096+row];
                ref[c]=u/sum;
                ss+=ref[c]*ref[c];
            }
            for (int c=0;c<128;c++) {
                int i=t*4096+h*128+c;
                double u=ref[c]*norm[c]/sqrt(ss/128+1e-6)/(1+exp(-z[i]));
                if (different(out[i],u)) { printf("BD-GDN %d %d %g %g\n",n,i,out[i],u); return 1; }
            }
        }
    }
    return 0;
}

int main(int argc,char **argv) {
    if (cuda_start()) return 1;
    if (argc==2 && !strcmp(argv[1],"--router")) return router();
    if (argc==2 && !strcmp(argv[1],"--bench-head"))
        return head(142742,1,1) || head(142742,4,1) || head(142742,7,1) || head(248320,1,1) || head(248320,2,1);
    for (int n=1; n<=HEAD_ROWS; n++)
        if (head(1023+n,n,0)) { puts("CUDA vocabulary peak mismatch"); return 1; }
    if (head(HEAD_SLICE*(HEAD_HINTS+2)+5,4,0)) { puts("CUDA draft hints mismatch"); return 1; }
    int bench=argc==2 && !strcmp(argv[1],"--bench-mtp");
    if (mtp_bank(0,bench) || mtp_bank(1,bench)) { puts("CUDA MTP bank mismatch"); return 1; }
    if (bench) return 0;
    if (target_rope()) { puts("CUDA target head normalization or rotation mismatch"); return 1; }
    if (tiled_projections()) { puts("CUDA packed BF16 projection mismatch"); return 1; }
    if (draft_mlp()) { puts("CUDA draft MLP mismatch"); return 1; }
    if (draft_attention()) { puts("CUDA draft attention mismatch"); return 1; }
    if (dense()) { puts("CUDA BF16 mismatch"); return 1; }
    if (split_projection()) { puts("CUDA split output projection mismatch"); return 1; }
    if (ple_rows()) { puts("CUDA PLE ring or residual mismatch"); return 1; }
    if (hc_down()) { puts("CUDA down and injection mismatch"); return 1; }
    if (hc_mix()) { puts("CUDA hyper-connection mix mismatch"); return 1; }
    if (experts()) { puts("CUDA NVFP4 mismatch"); return 1; }
    if (convolution()) { puts("CUDA convolution mismatch"); return 1; }
    if (block_delta()) { puts("CUDA block diffusion mismatch"); return 1; }
    if (delta()) { puts("CUDA recurrence mismatch"); return 1; }
    puts("CUDA BF16, hyper-connection mixing, eight NVFP4 experts and four recurrent updates passed");
    return 0;
}
