#include "../src/kernels/exuo.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int experts(void) {
    float w[256], original[256];
    int ids[256], expected[256];
    for (int p=50; p<=100; p+=8) {
        for (int r=0; r<32; r++) {
            int order[8], b=r*8;
            float total=0, sum=0;
            for (int i=0; i<8; i++) {
                ids[b+i] = r%9 <= i ? -1 : b+i;
                expected[b+i] = -1;
                w[b+i] = (float)(r==8 ? 1 : rand()%10);
                original[b+i] = ids[b+i]<0 ? 0.0f : w[b+i];
                total += original[b+i];
                int j=i;
                while (j && original[b+order[j-1]]<original[b+i]) {
                    order[j]=order[j-1];
                    j--;
                }
                order[j]=i;
            }
            for (int j=0; j<8; j++) {
                int k=b+order[j];
                expected[k]=ids[k];
                sum+=original[k];
                if ((j==3 || j==5) && sum*100>=p*total) break;
            }
            for (int i=b; i<b+8; i++)
                original[i]=expected[i]<0 || !sum ? 0.0f : original[i]*total/sum;
        }
        cf_budget_experts(w,ids,32,p);
        for (int i=0; i<256; i++)
            if (ids[i]!=expected[i] || !(fabs(w[i]-original[i])<0.00001)) { printf("%d %d %d %d %f %f\n",p,i,ids[i],expected[i],w[i],original[i]); return 1; }
    }
    return 0;
}

static int widths(void) {
    // All four leading positions must survive. Later ties do not matter.
    float logits[7*16]={0};
    // Uniform mass gives a first step exactly on the threshold.
    int first=0, chosen=0;
    float cold=0;
    cf_dflash_width(logits,NULL,NULL,&first,&cold,&chosen,1,0,0.0625f,0,0);
    if (chosen!=2) return 1;
    // A cached match with underflowed mass is distinct from a missing ID.
    int cached[112]={0}, draft[7]={1};
    cached[1]=1;
    logits[1]=-1000;
    cf_dflash_width(logits,cached,draft,&first,&cold,&chosen,1,1,0.05f,0,0);
    if (chosen!=1) return 1;
    logits[1]=0;
    for (int i=0; i<4; i++) logits[16*i+7]=20;
    if (!cf_dflash_wide(logits,0) || !cf_dflash_wide(logits,1)) return 1;
    // A tie on step four gives survival near 0.5. Only packed targets
    // should risk the wider pass at this confidence.
    logits[3*16+8]=20;
    if (cf_dflash_wide(logits,0) || !cf_dflash_wide(logits,1)) return 1;
    // A series of individually likely choices can have low joint mass.
    logits[3*16+8]=0;
    for (int i=0; i<4; i++) logits[16*i+7]=4;
    if (cf_dflash_wide(logits,0) || !cf_dflash_wide(logits,1)) return 1;
    for (int i=0; i<4; i++) logits[16*i+7]=3;
    if (cf_dflash_wide(logits,0) || cf_dflash_wide(logits,1)) return 1;
    // A wide decision must not read the last three predictions.
    float prefix[4*16]={0};
    for (int i=0; i<3; i++) prefix[16*i]=20;
    if (cf_dflash_wide(prefix,1)) return 1;
    prefix[48]=20;
    if (!cf_dflash_wide(prefix,0)) return 1;
    // Compare the greedy shortcut with the full seven-position estimator.
    for (int r=0; r<512; r++) {
        for (int i=0; i<112; i++) logits[i]=(rand()%201-100)*0.25f;
        for (int packed=0; packed<2; packed++) {
            int slot=0,width=0;
            float temp=0;
            cf_dflash_width(logits,NULL,NULL,&slot,&temp,&width,1,0,packed ? 0.3f : 0.6f,0,0);
            if (cf_dflash_wide(logits,packed)!=(width>4)) return 1;
        }
    }
    float scores[3584], temps[32];
    int ids[3584], tokens[224], slots[32], out[32];
    for (int i=0; i<3584; i++) {
        scores[i]=(rand()%101-50)*0.125f;
        ids[i]=i%13;
    }
    for (int i=0; i<224; i++) tokens[i]=rand()%17;
    for (int r=0; r<32; r++) {
        slots[r]=31-r;
        temps[r]=r%4*0.5f;
    }
    for (int cache=0; cache<2; cache++) for (int cost=0; cost<=12; cost+=2) {
        cf_dflash_width(scores,ids,tokens,slots,temps,out,32,cache,0.03f,0.1f,cost);
        for (int r=0; r<32; r++) {
            int s=slots[r], width=1;
            double temp=temps[s] ? temps[s] : 1.0f, prob=1, sum=1, best=0.01;
            for (int j=0; j<7; j++) {
                double peak=0, mass=0, hit=0;
                for (int i=0; i<16; i++) {
                    double p=exp(scores[r*112+j*16+i]/temp);
                    mass+=p;
                    if (p>peak) peak=p;
                    if (cache && ids[s*112+j*16+i]==tokens[r*7+j]) hit+=p;
                }
                prob*=(hit ? hit : peak)/mass;
                sum+=prob;
                double rate=sum/(100+(j+1)*cost);
                if (cost ? rate>best : prob>=(temps[s]?0.1:0.03)) {
                    width=j+2;
                    best=rate;
                }
            }
            if (out[s]!=width) return 1;
        }
    }
    return 0;
}

int main(void) {
    if (experts()) { puts("expert budget mismatch"); return 1; }
    if (widths()) { puts("DFlash width mismatch"); return 1; }
    puts("Exuo: 224 expert rows, 448 DFlash widths and 1024 greedy decisions passed");
    return 0;
}
