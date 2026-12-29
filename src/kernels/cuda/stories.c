// CFabric CUDA intrinsics for block barriers, shared storage and shuffles.
// One 512-thread block owns a sequence. Eight adjacent threads reduce a row.
// Every warp participates in its shuffles, including the padded FFN rows.
#ifndef CFLLM_HIP_KERNELS
#include "scratch.h"
#define STORY_FN static
#define STORY_GRID
#endif

STORY_FN float reduce8(float z) {
    z+=cf_cuda_shuffle_xor(z,4);
    z+=cf_cuda_shuffle_xor(z,2);
    return z+cf_cuda_shuffle_xor(z,1);
}

// Issue the eight loads per lane together in both projections.
STORY_FN float partial64(const float *w, const float *x, int col, float z) {
    z+=w[col]*x[col];
    z+=w[col+8]*x[col+8];
    z+=w[col+16]*x[col+16];
    z+=w[col+24]*x[col+24];
    z+=w[col+32]*x[col+32];
    z+=w[col+40]*x[col+40];
    z+=w[col+48]*x[col+48];
    z+=w[col+56]*x[col+56];
    return z;
}

STORY_FN float dot64(const float *w, const float *x, int col) {
    return reduce8(partial64(w,x,col,0.0f));
}

STORY_FN float dot172(const float *w, const float *x, int col) {
    float z=partial64(w,x,col,0.0f);
    z=partial64(w+64,x+64,col,z);
    z+=w[col+128]*x[col+128];
    z+=w[col+136]*x[col+136];
    z+=w[col+144]*x[col+144];
    z+=w[col+152]*x[col+152];
    z+=w[col+160]*x[col+160];
    if(col<4) z+=w[col+168]*x[col+168];
    return reduce8(z);
}

STORY_FN void norm(const float *x, const float *w, float *y, int i) {
    if (i<32) {
        float a=x[i], b=x[i+32];
        float sum=cf_cuda_warp_sum(a*a+b*b);
        float s=cf_cuda_rsqrt(sum/64.0f+1e-5f);
        y[i]=a*s*w[i];
        y[i+32]=b*s*w[i+32];
    }
    cf_cuda_barrier();
}

// One warp per head, with time contiguous in each KV channel. Keep the eight
// weighted sums in registers and rescale when a later tile raises the peak.
// Mask the tail after loading a valid slot so all lanes reach each shuffle.
STORY_FN void attend(const float *q, const float *k, const float *v,
                   float *out, int pos, int lane) {
    float mass=0;
    float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    float peak=-3.4e38f;
    for (int t=0;t<=pos;t+=32) {
        int base=t+lane;
        int idx=base>pos?pos:base;
        float score=0;
        score+=q[0]*k[idx];
        score+=q[1]*k[512+idx];
        score+=q[2]*k[1024+idx];
        score+=q[3]*k[1536+idx];
        score+=q[4]*k[2048+idx];
        score+=q[5]*k[2560+idx];
        score+=q[6]*k[3072+idx];
        score+=q[7]*k[3584+idx];
        score*=0.3535533905932738f;
        float high=cf_cuda_warp_max(score);
        if (high>peak) {
            float scale=cf_cuda_exp2((peak-high)*1.4426950408889634f);
            peak=high;
            mass*=scale;
            s0*=scale;
            s1*=scale;
            s2*=scale;
            s3*=scale;
            s4*=scale;
            s5*=scale;
            s6*=scale;
            s7*=scale;
        }
        float z=base>pos ? 0 : cf_cuda_exp2((score-peak)*1.4426950408889634f);
        mass+=z;
        s0+=z*v[idx];
        s1+=z*v[512+idx];
        s2+=z*v[1024+idx];
        s3+=z*v[1536+idx];
        s4+=z*v[2048+idx];
        s5+=z*v[2560+idx];
        s6+=z*v[3072+idx];
        s7+=z*v[3584+idx];
    }
    mass=cf_cuda_warp_sum(mass);
    s0=cf_cuda_warp_sum(s0);
    s1=cf_cuda_warp_sum(s1);
    s2=cf_cuda_warp_sum(s2);
    s3=cf_cuda_warp_sum(s3);
    s4=cf_cuda_warp_sum(s4);
    s5=cf_cuda_warp_sum(s5);
    s6=cf_cuda_warp_sum(s6);
    s7=cf_cuda_warp_sum(s7);
    if (!lane) {
        out[0]=s0/mass;
        out[1]=s1/mass;
        out[2]=s2/mass;
        out[3]=s3/mass;
        out[4]=s4/mass;
        out[5]=s5/mass;
        out[6]=s6/mass;
        out[7]=s7/mass;
    }
}

STORY_GRID void stories(const float *w, float *keys, float *values, float *logits,
             int *tokens, int start, int prompt, int end, int sample, int rows,
             const float *adapter) {
    const int attNorm=512*64, wq=attNorm+5*64, wk=wq+5*4096, wv=wk+5*2048;
    const int wo=wv+5*2048, ffnNorm=wo+5*4096, gate=ffnNorm+5*64;
    const int down=gate+5*11008, up=down+5*11008, finalNorm=up+5*11008;
#ifdef STORY_PAIR
    // Each half of the block owns one position. The barrier following
    // rotation publishes both sets of KV before either causal scan.
    const int groups=32;
    int side=cf_cuda_thread()/256, i=cf_cuda_thread()%256;
    float *x=SHARED_FLOATS(2*(64+64+96+64+172));
    x+=side*(64+64+96+64+172);
    logits+=side*512;
    start+=side;
    end=start+1;
    prompt=end;
#else
    const int groups=64;
    int i=cf_cuda_thread();
#ifdef CFLLM_HIP_KERNELS
    __shared__ float x[64+64+96+64+172];
#else
    float *x=SHARED_FLOATS(64+64+96+64+172);
#endif
#endif
    int row=i/8, col=i%8;
    float *y=x+64, *q=y+64, *ctx=q+96, *hidden=ctx+64;
    int next=0;
    for(int pos=start;pos<end;pos++) {
        if(i<64) {
            int token=pos<prompt ? tokens[pos] : next;
            x[i]=w[token*64+i];
        }
        cf_cuda_barrier();
        for(int l=0;l<5;l++) {
            int cache=l*32*512;
            norm(x,w+attNorm+l*64,y,i);
            for(int j=row;j<64;j+=groups) {
                float a=dot64(w+wq+l*4096+j*64,y,col);
                float b=dot64(w+(j<32?wk:wv)+l*2048+(j%32)*64,y,col);
                if(!col) {
                    q[j]=a;
                    if(j<32) q[64+j]=b;
                    else values[cache+(j-32)*512+pos]=b;
                }
            }
            cf_cuda_barrier();
            if(i<48) {
                int offset=finalNorm+64+pos*4+i%4;
                float c=w[offset], s=w[offset+2048];
                float u=q[2*i], v=q[2*i+1];
                float r=u*c-v*s, t=u*s+v*c;
                if(i<32) {
                    q[2*i]=r;
                    q[2*i+1]=t;
                } else {
                    int slot=cache+(2*i-64)*512+pos;
                    keys[slot]=r;
                    keys[slot+512]=t;
                }
            }
            cf_cuda_barrier();
            if(i<256) {
                int head=i/32, kv=cache+(head/2)*4096;
                attend(q+head*8,keys+kv,values+kv,ctx+head*8,pos,i%32);
            }
            cf_cuda_barrier();
            for(int j=row;j<64;j+=groups) {
                float z=dot64(w+wo+l*4096+j*64,ctx,col);
                if(!col) x[j]+=z;
            }
            cf_cuda_barrier();
            norm(x,w+ffnNorm+l*64,y,i);
            for (int j=row;j<192;j+=groups) {
                int base=l*11008+(j<172?j:0)*64;
                float g=dot64(w+gate+base,y,col);
                float u=dot64(w+up+base,y,col);
                if(!col && j<172) hidden[j]=u*g/(1.0f+cf_cuda_exp2(-g*1.4426950408889634f));
            }
            cf_cuda_barrier();
            for(int j=row;j<64;j+=groups) {
                float d=dot172(w+down+l*11008+j*172,hidden,col);
                if(!col) x[j]+=d;
            }
            cf_cuda_barrier();
        }
        if(pos+1<prompt) continue;
        norm(x,w+finalNorm,y,i);
        // Reuse the finished FFN workspace for the eight LoRA activations.
        if(adapter) {
            if(i<64) {
                float z=dot64(adapter+row*64,y,col);
                if(!col) hidden[row]=z;
            }
            cf_cuda_barrier();
        }

        // Each group scores a strided set of vocabulary rows. The first warp merges
        // their winners, breaking ties in favor of the lowest token ID.
        float high=-3.4e38f;
        int best=row;
        // All four eight-lane groups in a warp must reach reduce8, even
        // when only part of the final warp has live vocabulary rows.
        for(int j=row;j<((rows+3)&~3);j+=groups) {
            int token=j<rows ? j : 0;
            float score=dot64(w+token*64,y,col);
            if(adapter) score+=reduce8(adapter[8*64+token*8+col]*hidden[col]);
            if(j>=rows) continue;
            if(sample && !col) logits[j]=score;
            if(score>high) {
                high=score;
                best=j;
            }
        }
        if(sample) return;
        if(!col) {
            q[row]=high;
            ctx[row]=(float)best;
        }
        cf_cuda_barrier();
        if(i<32) {
            float a=q[i], b=q[i+groups-32];
            float peak=cf_cuda_warp_max(a>b?a:b);
            float left=a==peak ? -ctx[i] : -512.0f;
            float right=b==peak ? -ctx[i+groups-32] : -512.0f;
            float winner=cf_cuda_warp_max(left>right?left:right);
            if(!i) {
                tokens[pos+1]=(int)(-winner);
                hidden[0]=-winner;
            }
        }
        cf_cuda_barrier();
        next=(int)hidden[0];
        if(next<3 || next>=512) return;
    }
}
