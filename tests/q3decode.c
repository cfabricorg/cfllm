// Independent scalar checks and an optional full-checkpoint CPU regression.
#include "../src/models/q3decode.c"
#include <stdio.h>

static int projection(int width) {
    unsigned char w[3*Q3_FF/2],scale[3*Q3_FF/16];
    float x[2*Q3_FF],y[8]={0};
    Q3Linear a={w,scale,0.0625f,3,width};
    const double mag[]={0,0.5,1,1.5,2,3,4,6};
    for (int i=0;i<2*width;i++) x[i]=(i%13-6)*0.125f;
    for (int i=0;i<3*width/2;i++) w[i]=i*23+1;
    for (int i=0;i<3*width/16;i++) scale[i]=i%127;
    if (project(&a,x,y+1,2) || y[0]!=0 || y[7]!=0) return 1;
    for (int i=0;i<6;i++) {
        double sum=0;
        for (int j=0;j<width;j++) {
            int k=(i%3)*width+j;
            int bits=(w[k/2]>>((k%2)*4))&15;
            int s=scale[k/16],e=s>>3;
            double f=e ? (1+(s&7)/8.0)*pow(2,e-7) : s/512.0;
            sum+=x[(i/3)*width+j]*(bits&8 ? -1 : 1)*mag[bits&7]*f*0.0625;
        }
        if (fabs(sum-y[i+1])>0.001+fabs(sum)*0.00001) return 1;
    }
    scale[3*width/16-1]=127;
    return !project(&a,x,y+1,2);
}

static int attention_check(void) {
    float q[128],k[3*1024]={0},v[3*1024]={0},y[128],scores[3]={0};
    for (int j=0;j<128;j++) {
        q[j]=1;
        k[j]=1;
        k[1024+j]=0.875f;
        v[j]=j;
        v[1024+j]=-j;
        v[2048+j]=1e20f;
    }
    cf_q3_attend(q,k,v,scores,y,2);
    double b=exp(-16.0/sqrt(128.0));
    for (int i=0;i<128;i++) if (fabs(y[i]-i*(1-b)/(1+b))>1e-4) return 1;
    return scores[2]!=0;
}

static int snapshot(const char *dir) {
    Q3Model m;
    if (q3_open(&m,dir)) return 1;
    int bad=1,ids[]={79,23,220,19},invalid[]={Q3_VOCAB};
    Q3State *s=q3_state(&m,4);
    float *scores=malloc(Q3_VOCAB*sizeof(float));
    const float *out;
    float last[Q3_D];
    if (!s || !scores || q3_forward(s,ids,5) || q3_forward(s,invalid,1)) goto done;
    // Independent FP32 reference, raw UTF-8 prompt "p8 4".
    if (embed(s,ids,4)) goto done;
    norm(s->x,m.layers[0].input,s->h,4);
    if (project(&m.layers[0].q,s->h,s->q,4) ||
        fabs(s->q[3*Q3_D+3793]-0.8144697)>1e-5 || layer(s,0,4) ||
        fabs(s->x[3*Q3_D+1838]-5.813723)>1e-4) goto done;
    out=q3_forward(s,ids,4);
    if (!out || q3_forward(s,ids,1)) goto done;
    memcpy(last,out+3*Q3_D,sizeof(last));
    if (q3_head(&m,last,scores,1) || fabs(scores[13]-24.56074)>0.001 ||
        fabs(scores[672]-15.48305)>0.001) goto done;
    for (int i=0;i<Q3_VOCAB;i++) if (scores[i]>scores[13]) goto done;
    q3_reset(s);
    if (!q3_forward(s,ids,3) || q3_forward(s,invalid,1)) goto done;
    out=q3_forward(s,ids+3,1);
    if (!out || memcmp(last,out,sizeof(last))) goto done;
    bad=0;
done:
    free(scores);
    q3_free(s);
    q3_close(&m);
    return bad;
}

int main(int argc,char **argv) {
    q_threads(12);
    if (projection(16) || projection(Q3_D) || projection(Q3_FF) || attention_check()) return 1;
    puts("Qwen3 packed rows, invalid scales and causal attention passed");
    if (argc>1) {
        if (snapshot(argv[1])) return 1;
        puts("Qwen3 projection, first block, logits and split KV replay passed");
    }
    return 0;
}
