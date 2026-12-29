// Exercise the packed CUDA path without a checkpoint. One signed unit
// weight per partition makes every expected dot product exact, including
// the low BF16 activation fragment. Compare every token and channel.
#include "../src/kernels/linear.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { TOKENS=33, PITCH=48, ROWS=6144, COLS=1024 };
static unsigned short w[ROWS*COLS];
static float x[TOKENS*COLS],y[TOKENS*ROWS+2];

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

static int verify(LinearDriver *d,Address p,Address out,int op,int first,int width,int n) {
    int count=width*n;
    Address args[]={p+4L*8*n*first,out+4,count};
    for (int i=0;i<count+2;i++) y[i]=3.25f;
    if (d->put(out,y,4L*(count+2)) || cuda_diff_grid(op,args,count) ||
        d->get(y,out,4L*(count+2))) return 1;
    if (y[0]!=3.25f || y[count+1]!=3.25f) return 1;
    for (int i=0;i<count;i++) {
        int t=i/width,r=first+i%width;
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
    int lengths[]={1,15,16,17,31,32,33};
    for (int i=0;i<7;i++) {
        int n=lengths[i];
        if (cuda_diff_project(packed,input,partial,4096,COLS,n,1,8) ||
            verify(d,partial,out,DIFF_SUM,0,2048,n) ||
            verify(d,partial,out,DIFF_SUM,2048,1024,n) ||
            verify(d,partial,out,DIFF_SUM,3072,1024,n) ||
            cuda_diff_project(packed,input,partial,6144,COLS,n,1,8) ||
            verify(d,partial,out,DIFF_GLU,0,3072,n) ||
            cuda_diff_project(packed,input,partial,1024,COLS,n,1,8) ||
            verify(d,partial,out,DIFF_ADD,0,1024,n)) return 1;
        // The vocabulary projection writes unsplit logits. Include both
        // row groups of the last warp and the last partial token tile.
        if (cuda_diff_project(packed,input,out,ROWS,COLS,n,1,1) ||
            d->get(y,out,4L*n*ROWS)) return 1;
        for (int j=0;j<n*ROWS;j++) if (y[j]!=dot(j/ROWS,j%ROWS)) return 1;
    }
    return 0;
}

int main(void) {
    LinearDriver d;
    Address arena;
    long bytes=4L*PITCH*COLS+sizeof(w)+sizeof(x)+sizeof(w)+sizeof(y);
    if (cuda_linear_driver(&d) || d.alloc(&arena,bytes)) return 1;
    int failed=exercise(&d,arena);
    if (cuda_diff_wait()) failed=1;
    d.release(arena);
    if (!failed) puts("Packed diffusion projections and Chapel CUDA reductions passed");
    return failed;
}
