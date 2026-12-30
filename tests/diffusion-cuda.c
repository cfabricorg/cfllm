// Exercise the packed CUDA path without a checkpoint. One signed unit
// weight per partition makes every expected dot product exact, including
// the low BF16 activation fragment. Compare every token and channel.
#include "../src/kernels/linear.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { TOKENS=33, PITCH=48, ROWS=6144, COLS=1024 };
static const int lengths[]={1,15,16,17,31,32,33};
static unsigned short w[ROWS*COLS];
static float x[TOKENS*COLS],y[TOKENS*ROWS+2];

// Different affine weights and angles catch a misplaced Q/K boundary or
// a missing reset of the position index when the K heads begin.
static int rotary(LinearDriver *d,Address arena) {
    enum { N=5, Q=N*2048, K=N*1024 };
    float data[Q+K],weights[256],angles[N*128];
    Address w=arena+sizeof(data),a=w+sizeof(weights);
    for (int i=0;i<Q+K;i++) data[i]=(i%17-8)*.125f;
    for (int i=0;i<256;i++) weights[i]=(i+1)/256.f;
    for (int i=0;i<N*128;i++) angles[i]=sinf(i*.03125f);
    Address args[]={arena,arena+4*Q,w,w+512,a,N,0};
    if (d->put(arena,data,sizeof(data)) || d->put(w,weights,sizeof(weights)) ||
        d->put(a,angles,sizeof(angles)) || cuda_diff_grid(DIFF_ROPE,args,N*24*32) ||
        d->get(y,arena,sizeof(data))) return 1;
    for (int base=0;base<Q+K;base+=128) {
        int row=base<Q ? base/2048 : (base-Q)/1024;
        float *weight=weights+(base<Q ? 0 : 128);
        float sum=0;
        for (int i=0;i<128;i++) sum+=data[base+i]*data[base+i];
        float f=1/sqrtf(sum/128+1e-6f);
        for (int i=0;i<64;i++) {
            float lo=data[base+i]*f*weight[i],hi=data[base+i+64]*f*weight[i+64];
            float c=angles[row*128+i],s=angles[row*128+i+64];
            if (!(fabsf(y[base+i]-(lo*c-hi*s))<2e-6f &&
                  fabsf(y[base+i+64]-(hi*c+lo*s))<2e-6f)) return 1;
        }
    }
    return 0;
}

// Equal peaks across full stripes and their tail must favor the lower
// token. Neither control IDs nor padding can poison an otherwise valid row.
static int selection(LinearDriver *d,Address arena) {
    enum { VOCAB=151936 };
    static float scores[3*VOCAB];
    float result[6];
    for (int i=0;i<3*VOCAB;i++) scores[i]=-1000;
    scores[4095]=scores[4096]=scores[151551]=scores[151552]=0;
    scores[VOCAB+151642]=0;
    scores[VOCAB+151643]=scores[VOCAB+151645]=1000;
    scores[VOCAB+151644]=scores[VOCAB+151646]=1e30f;
    scores[2*VOCAB+151551]=1e30f;
    Address out=arena+sizeof(scores);
    if (d->put(arena,scores,sizeof(scores))) return 1;
    for (int stop=0;stop<=1;stop++) {
        Address args[]={arena,out,stop};
        if (cuda_diff_grid(DIFF_PICK,args,3*256) || d->get(result,out,sizeof(result)) ||
            result[0]!=4095 || result[1]!=.25f || result[2]!=(stop ? 151643 : 151642) ||
            result[3]!=(stop ? .5f : 1.f) || result[5]!=-1) return 1;
    }
    return 0;
}

// Cross the one/two-head cutoff, including a partial group of query rows.
// Compare with a scalar softmax over exactly the visible keys.
static int attention(LinearDriver *d,Address arena,int n) {
    enum { MAX_ROWS=65, KEYS=73 };
    static float q[MAX_ROWS*2048],k[KEYS*1024],v[KEYS*1024];
    Address dq=arena,dk=dq+sizeof(q),dv=dk+sizeof(k),out=dv+sizeof(v);
    for (int i=0;i<n*2048;i++) q[i]=(i*13%31-15)/16.f;
    for (int i=0;i<KEYS*1024;i++) {
        k[i]=(i*7%23-11)/8.f;
        v[i]=(i*5%17-8)/8.f;
    }
    if (d->put(dq,q,sizeof(q)) || d->put(dk,k,sizeof(k)) || d->put(dv,v,sizeof(v))) return 1;
    for (int mode=0;mode<5;mode++) {
        int end=mode==0 ? n : KEYS;
        int causal=mode==1 ? n : 0;
        int frozen=mode==2 ? 1 : mode==3 ? 9 : mode==4 ? n-1 : 0;
        Address args[]={dq,dk,dv,out,end,causal,n,frozen};
        if (cuda_diff_grid(DIFF_ATTEND,args,n*16*32) || d->get(y,out,n*2048*sizeof(float))) return 1;
        for (int h=0;h<n*16;h++) {
            int visible=causal ? end-n+h/16+1 : h/16<frozen ? end-n+frozen : end;
            int kv=h%16/2*128;
            double mass=0,weights[KEYS];
            for (int t=0;t<visible;t++) {
                double score=0;
                for (int j=0;j<128;j++) score+=q[h*128+j]*k[t*1024+kv+j];
                weights[t]=exp(score/sqrt(128.0));
                mass+=weights[t];
            }
            for (int j=0;j<128;j++) {
                double z=0;
                for (int t=0;t<visible;t++) z+=weights[t]*v[t*1024+kv+j];
                if (!(fabs(y[h*128+j]-z/mass)<2e-6)) {
                    fprintf(stderr,"attention end=%d causal=%d head=%d channel=%d\n",end,causal,h,j);
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int column(int r,int part) {
    return 128*part+(r*17+part*5)%128;
}

static float dot(int t,int r) {
    float z=0;
    for (int j=0;j<8;j++) {
        float a=x[t*COLS+column(r,j)];
        z+=((j+r/8)%3 ? a : -a);
    }
    return z;
}

// Exercise all nibble positions with either sign of the block scale.
// Each query selects one column in every K partition.
static int q4(LinearDriver *d,Address input,Address raw,Address packed,Address out) {
    // Two full blocks of four warps at 32 rows per warp.
    enum { R=256 };
    static unsigned char blocks[R*COLS/32*18];
    for (int i=0;i<R*COLS/32;i++) {
        unsigned char *p=blocks+i*18;
        p[1]=i%3 ? 0x38 : 0xbc; // +0.5 or -1
        for (int j=0;j<16;j++) p[j+2]=(i*71+j*53+i/32*19)&255;
    }
    for (int i=0;i<TOKENS*COLS;i++) x[i]=i%128==(i/COLS*23)%128 ? 1 : 0;
    long bytes=cuda_diff_bytes(R,COLS,LINEAR_Q4_0);
    if (bytes!=sizeof(blocks) && bytes!=2L*R*COLS) return 1;
    if (d->put(raw,blocks,sizeof(blocks)) || d->put(input,x,sizeof(x)) ||
        d->put(packed+bytes,x,4) || cuda_diff_pack(raw,packed,R,COLS,LINEAR_Q4_0) ||
        d->get(y,packed+bytes,4) || y[0]!=x[0]) return 1;
    for (int parts=1;parts<=8;parts*=8) for (int test=0;test<7;test++) {
        int n=lengths[test];
        int size=parts*R*n;
        if (d->put(out+4L*size,x,4) || cuda_diff_project(packed,input,out,R,COLS,n,0,parts) ||
            d->get(y,out,4L*(size+1)) || y[size]!=x[0]) return 1;
        for (int i=0;i<size;i++) {
            int r=i%R,t=i/R%n,part=i/R/n;
            float expected=0;
            for (int j=0;j<8/parts;j++) {
                int col=part*(COLS/parts)+j*128+t*23%128;
                unsigned char *p=blocks+(r*COLS+col)/32*18;
                int code=(p[2+col%16]>>(col%32/16*4))&15;
                expected+=(code-8)*(p[1]==0x38 ? .5f : -1.f);
            }
            if (y[i]!=expected) {
                fprintf(stderr,"Q4 partition=%d row=%d token=%d got %g expected %g\n",part,r,t,y[i],expected);
                return 1;
            }
        }
    }
    return 0;
}

static int verify(LinearDriver *d,Address p,Address out,int op,int n) {
    int size=n*1024,count=op==DIFF_QKV ? 4*size : op==DIFF_GLU ? 3*size : size;
    Address q=out+4,args[]={p,q,count};
    Address qkv[]={p,q,q+4L*size,q+8L*size,q+12L*size,size};
    for (int i=0;i<count+2;i++) y[i]=3.25f;
    if (d->put(out,y,4L*(count+2)) ||
        (op==DIFF_QKV ? cuda_diff_grid(op,qkv,size) : cuda_diff_grid(op,args,count)) ||
        d->get(y,out,4L*(count+2))) return 1;
    if (y[0]!=3.25f || y[count+1]!=3.25f) return 1;
    for (int i=0;i<count;i++) {
        int first=op==DIFF_QKV && i>=2*size ? i/size*1024 : 0;
        int width=op==DIFF_QKV ? (first ? 1024 : 2048) : count/n;
        int t=(i-first*n)/width,r=first+i%width;
        float z=dot(t,r);
        if (op==DIFF_ADD) z+=3.25f;
        if (op==DIFF_GLU) z=z/(1+expf(-z))*dot(t,r+width);
        float err=op==DIFF_GLU ? 2e-6f*(1+fabsf(z)) : 0;
        if (!(fabsf(y[i+1]-z)<=err)) {
            fprintf(stderr,"diffusion op=%d n=%d token=%d row=%d got %.9g expected %.9g\n",
                    op,n,t,r,y[i+1],z);
            return 1;
        }
    }
    return 0;
}

static int exercise(LinearDriver *d,Address arena) {
    Address scratch=arena,packed=scratch+4L*PITCH*COLS,input=packed+sizeof(w);
    Address partial=input+sizeof(x),out=partial+sizeof(w);
    for (int r=0;r<ROWS;r++) for (int j=0;j<8;j++)
        w[r*COLS+column(r,j)]=(j+r/8)%3 ? 0x3f80 : 0xbf80;
    for (int i=0;i<TOKENS*COLS;i++) x[i]=((i*117)%8191-4096)/4096.f;
    if (cuda_diff_start(d,scratch) || d->put(input,x,sizeof(x)) ||
        d->put(partial,w,sizeof(w)) || cuda_diff_pack(partial,packed,ROWS,COLS,LINEAR_BF16)) return 1;
    if (!cuda_diff_project(packed,input,partial,1024,COLS,1,1,4)) return 1;
    for (int i=0;i<7;i++) {
        int n=lengths[i];
        if (cuda_diff_project(packed,input,partial,4096,COLS,n,1,8) ||
            verify(d,partial,out,DIFF_QKV,n) ||
            cuda_diff_project(packed,input,partial,6144,COLS,n,1,8) ||
            verify(d,partial,out,DIFF_GLU,n) ||
            cuda_diff_project(packed,input,partial,1024,COLS,n,1,8) ||
            verify(d,partial,out,DIFF_ADD,n)) return 1;
        // The vocabulary projection writes unsplit logits. Include both
        // row groups of the last warp and the last partial token tile.
        if (cuda_diff_project(packed,input,out,ROWS,COLS,n,1,1) ||
            d->get(y,out,4L*n*ROWS)) return 1;
        for (int j=0;j<n*ROWS;j++) if (y[j]!=dot(j/ROWS,j%ROWS)) return 1;
    }
    return q4(d,input,partial,packed,out) || rotary(d,arena) ||
        attention(d,arena,19) || attention(d,arena,63) || attention(d,arena,64) ||
        attention(d,arena,65) || selection(d,arena);
}

int main(void) {
    LinearDriver d;
    Address arena;
    long bytes=4L*PITCH*COLS+sizeof(w)+sizeof(x)+sizeof(w)+sizeof(y);
    if (cuda_linear_driver(&d) || d.alloc(&arena,bytes)) return 1;
    int failed=exercise(&d,arena);
    if (cuda_diff_wait()) failed=1;
    d.release(arena);
    if (!failed) puts("Diffusion CUDA projections, Chapel reductions, attention and selection passed");
    return failed;
}
