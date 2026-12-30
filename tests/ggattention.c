// Independent attention checks for padded and circular caches.
#include "../src/kernels/ggdot.h"
#include "../src/kernels/ggml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { Rows=513, Width=512, Stride=1024, Step=263, Heads=8 };
static float keys[Rows*Stride],values[Rows*Stride],q[Heads*Step];
static unsigned short cache[Rows*Width];

static double micros(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e6+t.tv_nsec/1000.;
}

static int ring(int n,int width,int first,int capacity,int reps) {
    float scores[Rows],y[Width];
    double acc[Width]={0},mass=0;
    for (int t=0;t<n;t++) {
        int base=(first+t)%capacity*Stride;
        double dot=0;
        for (int j=0;j<width;j++) dot+=(double)q[j]*keys[base+j];
        double w=exp(dot);
        mass+=w;
        for (int j=0;j<width;j++) acc[j]+=w*values[base+j];
    }
    double start=micros();
    for (int i=0;i<reps;i++)
        gg_attend_f32(q,keys,values,scores,y,n,width,Stride,first,capacity);
    if (reps>1) printf("FP32 %d x %d %.1f us\n",n,width,(micros()-start)/reps);
    for (int j=0;j<width;j++)
        if (!(fabs(y[j]-(n ? acc[j]/mass : 0))<1e-5)) return 1;
    return 0;
}

static int grouped(int n,int d,int heads,int reps) {
    float peak[Heads],mass[Heads],y[Heads*Step];
    double start=micros();
    for (int i=0;i<reps;i++) {
        for (int h=0;h<heads;h++) {
            peak[h]=-INFINITY;
            mass[h]=0;
            for (int j=0;j<Step;j++) y[h*Step+j]=0;
        }
        for (int t=0;t<n;t++)
            gg_attend_row(q,Step,heads,d,cache+t*Width,cache+t*Width+256,
                          .125f,peak,mass,y,Step);
    }
    if (reps>1) printf("F16 %d x %d x %d %.1f us\n",n,d,heads,(micros()-start)/reps);
    for (int h=0;h<heads;h++) {
        double acc[256]={0},total=0;
        for (int t=0;t<n;t++) {
            const unsigned char *p=(const unsigned char *)(cache+t*Width);
            double dot=0;
            for (int j=0;j<d;j++) dot+=(double)q[h*Step+j]*gg_half(p+2*j);
            double w=exp(dot*.125);
            total+=w;
            for (int j=0;j<d;j++) acc[j]+=w*gg_half(p+512+2*j);
        }
        for (int j=0;j<d;j++)
            if (!(fabs(y[h*Step+j]/mass[h]-acc[j]/total)<1e-5)) return 1;
        if (y[h*Step+d]!=0) return 1;
    }
    return 0;
}

int main(void) {
    for (int i=0;i<Rows*Stride;i++) {
        keys[i]=(i%31-15)/64.f;
        values[i]=(i%47-23)/32.f;
    }
    for (int i=0;i<Heads*Step;i++) q[i]=(i%17-8)/32.f;
    for (int i=0;i<Rows*Width;i++)
        cache[i]=(i%3 ? 0x8000 : 0) | ((i*73+11)%0x3c00);
    int reps=getenv("CF_ATTENTION_BENCH") ? 100 : 1;
    if (ring(0,37,0,1,1) || ring(1,63,3,Rows,1) || ring(33,127,997,Rows,1) ||
        ring(Rows,256,1025,Rows,reps) || ring(Rows,512,0,2147483647,reps) ||
        grouped(7,37,3,1) || grouped(Rows,128,8,reps) || grouped(Rows,256,4,reps)) {
        puts("Attention mismatch");
        return 1;
    }
    puts("Circular FP32 and grouped F16 attention passed");
    return 0;
}
