#include "q4-wave.h"
namespace q4hip {
// Reuse the plugin's immutable cache, pinned staging area and worker
// stream. All uploads for a group finish before the first launch.
static int resident(Q4Matrix &m) {
    long stride=gg_row_bytes(m.type,m.cols);
    void *ptr;
    int rc=hip_resident(m.data,stride*m.rows*m.banks,budget,&ptr,upload);
    if (!rc) m.data=(const unsigned char *)ptr;
    return rc;
}

static int begin(const float *x,int count) {
    if (!worker.ready()) return 1;
    memcpy(worker.host,x,count*sizeof(float));
    return failed(hipMemcpyAsync(worker.device,worker.host,count*sizeof(float),
                                 hipMemcpyHostToDevice,worker.stream));
}

static int finish(int count) {
    bool error=failed(hipGetLastError()) ||
        failed(hipMemcpyAsync(worker.host,worker.device+Worker::inputs,count*sizeof(float),
                              hipMemcpyDeviceToHost,worker.stream));
    return failed(hipStreamSynchronize(worker.stream)) || error;
}

static int projections(const Q4Matrix *matrices,int count,const float *x,int n,float **out) {
    if (n<1 || n>8 || count<1 || count>4) return 1;
    Q4Matrix m[4];
    int cols=matrices[0].cols,total=0;
    if (cols<1 || cols>Worker::inputs/n) return 1;
    for (int i=0;i<count;i++) {
        m[i]=matrices[i];
        if (m[i].cols!=cols || m[i].banks!=1 || m[i].rows<1 ||
            m[i].rows>(Worker::outputs-total)/n) return 1;
        switch (m[i].type) {
        case GG_Q3_K: case GG_Q8_0: case GG_BF16: break;
        default: return -1;
        }
        total+=m[i].rows*n;
        int rc=resident(m[i]);
        if (rc) return rc;
    }
    if (begin(x,n*cols)) return 1;
    int offset=0;
    for (int i=0;i<count;i++) {
        int waves=m[i].rows*((n+3)/4);
        int stride=gg_row_bytes(m[i].type,cols);
        float *y=worker.device+Worker::inputs+offset;
        auto stream=worker.stream;
        if (m[i].type==GG_Q8_0)
            dense<GG_Q8_0><<<(waves+3)/4,128,0,stream>>>(m[i],stride,worker.device,y,n);
        else if (m[i].type==GG_BF16)
            dense<GG_BF16><<<(waves+3)/4,128,0,stream>>>(m[i],stride,worker.device,y,n);
        else
            dense<GG_Q3_K><<<(waves+3)/4,128,0,stream>>>(m[i],stride,worker.device,y,n);
        offset+=m[i].rows*n;
    }
    if (finish(total)) return 1;
    offset=0;
    for (int i=0;i<count;i++) {
        memcpy(out[i],worker.host+offset,n*m[i].rows*sizeof(float));
        offset+=m[i].rows*n;
    }
    return 0;
}

static int experts(const Q4Matrix *banks,const float *x,int n,const int *ids,
                   const int *widths,const float *weights,float *out) {
    if (n<1 || n>8) return 1;
    Routes routes{};
    for (int t=0;t<n;t++) {
        if (widths[t]<1 || widths[t]>8) return 1;
        routes.widths[t]=widths[t];
        for (int j=t*8;j<t*8+widths[t];j++) {
            if (ids[j]<0 || ids[j]>=banks[0].banks) return 1;
            routes.ids[j]=ids[j];
            routes.weights[j]=weights[j];
        }
    }
    Q4Matrix m[3];
    for (int i=0;i<3;i++) {
        m[i]=banks[i];
        if (m[i].type!=banks[0].type ||
            (m[i].type!=GG_Q3_K && m[i].type!=GG_IQ4_XS) ||
            m[i].banks!=m[0].banks ||
            m[i].cols!=(i==2 ? 512 : 2048) || m[i].rows!=(i==2 ? 2048 : 512) ||
            resident(m[i])) return 1;
    }
    if (begin(x,n*2048)) return 1;
    float *result=worker.device+Worker::inputs,*hidden=result+n*2048;
    auto stream=worker.stream;
    if (m[0].type==GG_IQ4_XS) {
        gate_up<GG_IQ4_XS><<<n*8*512/4,128,0,stream>>>(m[0].data,m[1].data,worker.device,hidden,routes);
        down<GG_IQ4_XS><<<n*2048/4,128,0,stream>>>(m[2].data,hidden,result,routes);
    } else {
        gate_up<GG_Q3_K><<<n*8*512/4,128,0,stream>>>(m[0].data,m[1].data,worker.device,hidden,routes);
        down<GG_Q3_K><<<n*2048/4,128,0,stream>>>(m[2].data,hidden,result,routes);
    }
    if (finish(n*2048)) return 1;
    memcpy(out,worker.host,n*2048*sizeof(float));
    return 0;
}
}

extern "C" const Q4Backend *cfllm_q4_hip_v1(long dense_bytes,const long *bytes,int workers,int *layers) {
    static const Q4Backend api={nullptr,q4hip::projections,q4hip::experts};
    size_t available,total;
    if (failed(hipSetDevice(0)) || failed(hipMemGetInfo(&available,&total))) return nullptr;
    // Leave space for every worker, ROCm runtime allocations and
    // fragmentation. A fixed reserve keeps large projection uploads
    // (for example the output head) from failing near the limit.
    size_t reserve=(1UL<<30)+workers*(Worker::inputs+Worker::outputs)*sizeof(float);
    if (available<=reserve) return nullptr;
    budget=available-reserve;
    size_t remaining=budget>(size_t)dense_bytes ? budget-dense_bytes : 0;
    *layers=0;
    while (*layers<40 && bytes[*layers]>0 && (size_t)bytes[*layers]<=remaining) {
        remaining-=bytes[*layers];
        ++*layers;
    }
    return &api;
}
