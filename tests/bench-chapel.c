// Warm CPU kernel timings. Run the numerical tests separately with make check.
#include "../src/kernels/dense.h"
#include "../src/kernels/qwen4.h"
#include "../src/models/q3ops.h"
#include "../src/train/lora.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { Cols=2048, Rows=4096, Visible=257, KV=Visible*1024, MaxRank=16,
       Weights=(Cols+Rows)*MaxRank, Trials=7, Rounds=250 };
enum { Rms, Bf16, Attend, AttendGrad, Delta, Project, Backward, Pullback, Operations };
static float x[Cols], w[Weights], dy[Rows], z[MaxRank], y[Rows], dw[Weights], dx[Cols];
static float k[KV],v[KV],dk[KV],dv[KV],p[Visible],dp[Visible],state[128*128];
static unsigned short bf16[Cols];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e6+t.tv_nsec/1000.0;
}

static double sample(int op,int rank) {
    memset(y,0,sizeof(y));
    memset(dx,0,sizeof(dx));
    memset(dw,0,sizeof(dw));
    if (op==AttendGrad) {
        memset(dk,0,sizeof(dk));
        memset(dv,0,sizeof(dv));
    }
    if (op==Delta) memset(state,0,sizeof(state));
    if (op==Backward) cf_lora_add(x,w,z,y,Rows,Cols,rank);
    double start=now();
    for (int j=0;j<Rounds;j++) {
        switch (op) {
        case Rms: cf_rms_row(x,w,y,Cols,1e-6f); break;
        case Bf16: cf_q3_rms(x,bf16,y,Cols); break;
        case Attend: cf_q3_attend(x,k,v,p,y,Visible); break;
        case AttendGrad: cf_q3_attend_grad(x,k,v,dy,dx,dk,dv,p,dp,Visible); break;
        case Delta: cf_delta_head(x,k,v,dy,w,state,y,0.75f,0.1f); break;
        case Project: cf_lora_project(x,w,z,y,Rows,Cols,rank,1.5f); break;
        case Backward: cf_lora_backward(x,w,z,dy,dw,Rows,Cols,rank); break;
        case Pullback: cf_lora_pullback(x,w,dy,dw,dx,Rows,Cols,rank,1.5f); break;
        }
    }
    return (now()-start)/Rounds;
}

int main(void) {
    for (int i=0;i<Cols;i++) {
        x[i]=(i%11-5)*0.125f;
        bf16[i]=i%2 ? 0x3f80 : 0xbf00;
    }
    for (int i=0;i<Rows;i++) dy[i]=(i%5-2)*0.125f;
    for (int i=0;i<Weights;i++) w[i]=(i%13-6)*0.03125f;
    for (int i=0;i<KV;i++) {
        k[i]=(i%13-6)*0.03125f;
        v[i]=(i%7-3)*0.03125f;
    }

    const char *names[]={"rms-f32","rms-bf16","q3-attend","q3-attend-grad","delta-head",
                         "lora-project","lora-backward","lora-pullback"};
    printf("kernel rank median_us\n");
    for (int op=0;op<Operations;op++) {
        int first=op<Project ? 0 : 4;
        int last=op<Project ? 0 : MaxRank;
        for (int rank=first;rank<=last;rank+=rank==4 ? 4 : 8) {
            double times[Trials];
            sample(op,rank);
            for (int i=0;i<Trials;i++) {
                double t=sample(op,rank);
                if (!(t>0 && isfinite(y[0]) && isfinite(dx[0]) && isfinite(dw[0]))) return 1;
                int j=i;
                while (j>0 && times[j-1]>t) { times[j]=times[j-1]; j--; }
                times[j]=t;
            }
            printf("%s %d %.3f\n",names[op],rank,times[Trials/2]);
        }
    }
    return 0;
}
