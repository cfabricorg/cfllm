#include "cf_cuda.h"

// One warp. Lanes own two or four consecutive expert IDs. Break ties
// globally by the lowest ID. Only the original probability enters the sum.
void froute(const float *scores,const float *bias,int *ids,float *prob,unsigned n,unsigned count) {
    unsigned lane=cf_cuda_lane(),first=lane*(n/32);
    unsigned token=cf_cuda_block();
    scores+=token*n; ids+=token*count; prob+=token*count;
    float high=-1e30f;
    for (unsigned j=0;j<n/32;j++) {
        float a=scores[first+j];
        if (a>high) high=a;
    }
    high=cf_cuda_warp_max(high);
    float p[4],rank[4];
    for (unsigned j=0;j<n/32;j++) {
        float z=scores[first+j];
        float v=bias ? 1/(1+cf_cuda_exp2(-1.44269504f*z)) : cf_cuda_exp2((z-high)*1.44269504f);
        p[j]=v;
        rank[j]=v+(bias ? bias[first+j] : 0);
    }
    float sum=0;
    for (unsigned i=0;i<count;i++) {
        unsigned best=0;
        for (unsigned j=1;j<n/32;j++) if (rank[j]>rank[best]) best=j;
        float top=cf_cuda_warp_max(rank[best]);
        float winner=cf_cuda_warp_max(rank[best]==top ? -(float)(first+best) : -256.0f);
        unsigned id=(unsigned)(-winner);
        float value=cf_cuda_warp_sum(first+best==id ? p[best] : 0);
        if (first+best==id) rank[best]=-1e30f;
        sum+=value;
        if (!lane) { ids[i]=id<n ? id : 0; prob[i]=value; }
    }
    if (!lane) for (unsigned i=0;i<count;i++) prob[i]=prob[i]/sum*(bias ? 1.8f : 1);
}
