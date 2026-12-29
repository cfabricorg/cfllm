#include "gptoss.h"
#include <math.h>

// GGML MXFP4 blocks store one E8M0 exponent and 16 split-half E2M1 pairs.
float gpt_dot(const unsigned char *row, const float *x) {
    static const float v[16]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
    float sum=0;
    for (int i=0;i<GPT_WIDTH;i+=32,row+=17) {
        float block=0;
        for (int j=0;j<16;j++) {
            int b=row[1+j];
            block+=v[b&15]*x[i+j]+v[b>>4]*x[i+j+16];
        }
        sum+=ldexpf(block,(int)row[0]-127);
    }
    return sum;
}

void gpt_route(const GptMoe *m, const float *x, float *norm, int *ids, float *scores) {
    gpt_route_selected(m,x,norm,ids,scores,GPT_TOP,0);
}

void gpt_route_selected(const GptMoe *m,const float *x,float *norm,int *ids,float *scores,
                        int top,const unsigned char *drop) {
    float sq=0;
    for (int i=0;i<GPT_WIDTH;i++) sq+=x[i]*x[i];
    float scale=1/sqrtf(sq/GPT_WIDTH+1e-5f);
    for (int i=0;i<GPT_WIDTH;i++) norm[i]=x[i]*scale*m->norm[i];
    int seen=0;
    for (int e=0;e<GPT_EXPERTS;e++) {
        if (drop && drop[e]) continue;
        float s=m->router_bias[e];
        for (int i=0;i<GPT_WIDTH;i++) s+=norm[i]*m->router[e*GPT_WIDTH+i];
        int k=seen<top ? seen : top;
        seen++;
        while (k && s>scores[k-1]) {
            if (k<top) { scores[k]=scores[k-1]; ids[k]=ids[k-1]; }
            k--;
        }
        if (k<top) { scores[k]=s; ids[k]=e; }
    }
    float total=0, best=scores[0];
    for (int k=0;k<top;k++) total+=(scores[k]=expf(scores[k]-best));
    for (int k=0;k<top;k++) scores[k]/=total;
}

// One token, including pre-FFN RMSNorm and the residual connection.
void gpt_moe(const GptMoe *m, const float *x, float *out) {
    float norm[GPT_WIDTH], hidden[GPT_WIDTH], scores[GPT_TOP];
    int ids[GPT_TOP];
    gpt_route(m,x,norm,ids,scores);
    for (int i=0;i<GPT_WIDTH;i++) out[i]=x[i];
    for (int k=0;k<GPT_TOP;k++) {
        int base=ids[k]*GPT_WIDTH;
        for (int i=0;i<GPT_WIDTH;i++) {
            int r=base+i;
            float gate=gpt_dot(m->gate+r*GPT_ROW,norm)+m->gate_bias[r];
            float up=gpt_dot(m->up+r*GPT_ROW,norm)+m->up_bias[r];
            gate=fminf(gate,7);
            up=fmaxf(-7,fminf(7,up));
            hidden[i]=(up+1)*gate/(1+expf(-1.702f*gate));
        }
        for (int i=0;i<GPT_WIDTH;i++) {
            int r=base+i;
            out[i]+=scores[k]*(gpt_dot(m->down+r*GPT_ROW,hidden)+m->down_bias[r]);
        }
    }
}
