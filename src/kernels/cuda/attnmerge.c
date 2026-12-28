#include "cf_cuda.h"
#include "attention.h"

// Merge independent softmax partitions in increasing time order. Gate
// the normalized result once. Ignore every excess split in a short row.
void attnmerge(const float *partial,const unsigned *indices,const float *queries,
               float *output,unsigned parts,unsigned first) {
    unsigned id=__cf_tid();
    unsigned channel=id%256;
    unsigned head=(id/256)%16;
    unsigned row=id/4096;
    unsigned count=indices ? indices[row*ATTENTION_STRIDE] : first+row;
    const float *p=partial+(row*parts*16+head)*ATTENTION_PARTIAL;
    float peak=p[256], mass=p[257], sum=p[channel];
    for (unsigned i=ATTENTION_SPLIT; i<count; i+=ATTENTION_SPLIT) {
        p+=16*ATTENTION_PARTIAL;
        float other=p[256];
        float next=peak>other ? peak : other;
        float a=cf_cuda_exp2((peak-next)*1.44269504f);
        float b=cf_cuda_exp2((other-next)*1.44269504f);
        mass=a*mass+b*p[257];
        sum=a*sum+b*p[channel];
        peak=next;
    }
    float gate=queries[(row*16+head)*512+256+channel];
    output[id]=(sum/mass)/(1.0f+cf_cuda_exp2(-gate*1.44269504f));
}
