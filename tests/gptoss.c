#include "../src/models/gptoss.h"
#include <math.h>
#include <stdio.h>

int main(int argc, char **argv) {
    float x[GPT_WIDTH]={0}, out[GPT_WIDTH];
    unsigned char row[GPT_ROW]={0};
    row[0]=128;
    row[1]=0xf1;
    row[17]=126;
    row[33]=0x57;
    x[0]=2; x[16]=3; x[47]=4; x[63]=6;
    if (gpt_dot(row,x)!=2-36+12+9) return 1;
    GptWeights g;
    if (argc!=2 || gpt_open(argv[1],&g)) return 1;
    for (int i=0;i<GPT_WIDTH;i++) x[i]=sinf(i*.031f);
    for (int l=0;l<GPT_LAYERS;l+=GPT_LAYERS-1) {
        float scores[GPT_TOP], norm[GPT_WIDTH];
        int ids[GPT_TOP];
        gpt_route(&g.layers[l],x,norm,ids,scores);
        float sum=0;
        for (int k=0;k<GPT_TOP;k++) {
            if (k && scores[k]>scores[k-1]) return 1;
            for (int j=0;j<k;j++) if (ids[j]==ids[k]) return 1;
            sum+=scores[k];
        }
        if (!(fabsf(sum-1)<1e-5f)) return 1;
        gpt_moe(&g.layers[l],x,out);
        float change=0;
        for (int i=0;i<GPT_WIDTH;i++) change+=fabsf(out[i]-x[i]);
        if (!isfinite(change) || !change) return 1;
        printf("layer %d experts %d %d %d %d residual L1 %.6f\n",l,ids[0],ids[1],ids[2],ids[3],change);
    }
    gpt_close(&g);
    return 0;
}
