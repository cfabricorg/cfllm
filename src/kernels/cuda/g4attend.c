#include "scratch.h"

// A block scores at most 1024 positions. Global heads split long
// prefixes into equal spans for a stable softmax merge in fmerge.
void g4attend(const float *q,const float *k,const float *v,float *out,
              unsigned pos,unsigned width,unsigned rows,unsigned parts) {
    // Neighboring blocks share the same K/V head and time span.
    unsigned id=cf_cuda_block(), head=(id%rows)*32+(id/rows)%32;
    unsigned part=id/(rows*32), tid=cf_cuda_thread(), lane=cf_cuda_lane();
    unsigned block=head*parts+part, kv=width==256 ? 4096 : 2048;
    unsigned end=pos+head/32+1, offset=(head%32)*(kv/width)/32*width;
    unsigned start=width==256 && end>1024 ? end-1024 : 0;
    unsigned first=start+(end-start)*part/parts;
    unsigned visible=start+(end-start)*(part+1)/parts-first;
    unsigned mask=width==256 ? 2047 : 0xffffffffu;
    out+=parts==1 ? head*width : block*(width+2);
    q+=head*width;
    k+=offset;
    v+=offset;
    float *s=SHARED_FLOATS(1024);
    for (unsigned t=tid/32;t<visible;t+=8) {
        float dot=0;
        const float *key=k+((first+t)&mask)*kv;
        for (unsigned j=lane;j<width;j+=256) {
#define PRODUCT(i) dot+=q[j+(i)*32]*key[j+(i)*32];
            PRODUCT(0) PRODUCT(1) PRODUCT(2) PRODUCT(3)
            PRODUCT(4) PRODUCT(5) PRODUCT(6) PRODUCT(7)
        }
        dot=cf_cuda_warp_sum(dot);
        if (!lane) s[t]=dot;
    }
    cf_cuda_barrier();
    // Every warp reduces the same row, then owns a disjoint set of channels.
    float peak=-3.4e38f;
    for (unsigned t=lane;t<visible;t+=32) if (s[t]>peak) peak=s[t];
    peak=cf_cuda_warp_max(peak);
    cf_cuda_barrier();
    for (unsigned t=tid;t<visible;t+=256) s[t]=cf_cuda_exp2((s[t]-peak)*1.44269504f);
    cf_cuda_barrier();
    float mass=0;
    for (unsigned t=lane;t<visible;t+=32) mass+=s[t];
    mass=cf_cuda_warp_sum(mass);
    for (unsigned j=tid;j<width;j+=256) {
        float sum=0;
        unsigned t=0;
        for (;t+7<visible;t+=8) {
#define VALUE(i) sum+=s[t+i]*v[((first+t+i)&mask)*kv+j];
            VALUE(0) VALUE(1) VALUE(2) VALUE(3)
            VALUE(4) VALUE(5) VALUE(6) VALUE(7)
        }
        for (;t<visible;t++) sum+=s[t]*v[((first+t)&mask)*kv+j];
        out[j]=parts==1 ? sum/mass : sum;
    }
    if (parts>1 && !tid) { out[width]=peak; out[width+1]=mass; }
}
