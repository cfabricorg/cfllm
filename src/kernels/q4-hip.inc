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

enum { DELTA_HISTORY_FLOATS=24576, DELTA_MATRIX_FLOATS=524288,
       DELTA_FLOATS=DELTA_HISTORY_FLOATS+DELTA_MATRIX_FLOATS };
struct DeltaEntry { void *host; float *device; };
static DeltaEntry delta_entries[2048];
static int delta_count;
static pthread_mutex_t delta_lock=PTHREAD_MUTEX_INITIALIZER;

static int delta_slot_locked(void *host) {
    for (int i=0;i<delta_count;i++)
        if (delta_entries[i].host==host) return i;
    return -1;
}

static int delta_ensure_locked(void *host,float **device) {
    int slot=delta_slot_locked(host);
    if (slot>=0) { *device=delta_entries[slot].device; return 0; }
    if (delta_count>=2048) return 1;
    float *p=nullptr;
    if (failed(hipMalloc((void **)&p,DELTA_FLOATS*sizeof(float)))) return 1;
    if (failed(hipMemcpy(p,host,DELTA_FLOATS*sizeof(float),hipMemcpyHostToDevice))) {
        failed(hipFree(p));
        return 1;
    }
    delta_entries[delta_count++]=(DeltaEntry){host,p};
    *device=p;
    return 0;
}

static int delta_layer(void *state,const void *filter,const float *packed,const float *gate,
                       const float *norm,float *out,const float *alphas,const float *betas,
                       int heads_gguf) {
    if (!worker.ready()) return 1;
    float *dev_state;
    pthread_mutex_lock(&delta_lock);
    int bad=delta_ensure_locked(state,&dev_state);
    pthread_mutex_unlock(&delta_lock);
    if (bad) return bad;
    void *dev_filter;
    if (hip_resident(filter,8192L*4*2,budget,&dev_filter,upload)) return 1;
    const int staged=8192+4096+32+32+128;
    float *h=worker.host;
    memcpy(h,packed,8192*sizeof(float));
    memcpy(h+8192,gate,4096*sizeof(float));
    memcpy(h+12288,alphas,32*sizeof(float));
    memcpy(h+12320,betas,32*sizeof(float));
    memcpy(h+12352,norm,128*sizeof(float));
    hipStream_t stream=worker.stream;
    if (failed(hipMemcpyAsync(worker.device,h,staged*sizeof(float),
                              hipMemcpyHostToDevice,stream))) return 1;
    float *d=worker.device,*result=d+Worker::inputs;
    delta_conv<<<32,256,0,stream>>>(d,(const unsigned short *)dev_filter,dev_state,d);
    delta_mem<<<256,128,0,stream>>>(d,dev_state+DELTA_HISTORY_FLOATS,
                                    d+12288,d+12320,result,heads_gguf);
    delta_gate<<<32,32,0,stream>>>(result,d+8192,d+12352);
    if (finish(4096)) return 1;
    memcpy(out,worker.host,4096*sizeof(float));
    return 0;
}

static int delta_copy(void *dst,const void *src) {
    pthread_mutex_lock(&delta_lock);
    int si=delta_slot_locked((void *)src);
    if (si<0) { pthread_mutex_unlock(&delta_lock); return 0; }
    float *dstdev;
    if (delta_ensure_locked(dst,&dstdev)) { pthread_mutex_unlock(&delta_lock); return -1; }
    float *srcdev=delta_entries[si].device;
    int bad=hipMemcpy(dstdev,srcdev,DELTA_FLOATS*sizeof(float),hipMemcpyDeviceToDevice)!=hipSuccess ||
            hipMemcpy(dst,srcdev,DELTA_FLOATS*sizeof(float),hipMemcpyDeviceToHost)!=hipSuccess;
    pthread_mutex_unlock(&delta_lock);
    return bad ? -1 : 1;
}

static void delta_free(void *state) {
    pthread_mutex_lock(&delta_lock);
    int slot=delta_slot_locked(state);
    if (slot>=0) {
        failed(hipFree(delta_entries[slot].device));
        delta_entries[slot]=delta_entries[--delta_count];
    }
    pthread_mutex_unlock(&delta_lock);
}

static int dense_launch(Q4Matrix m,const float *x,float *out,int n) {
    int stride=gg_row_bytes(m.type,m.cols);
    int waves=m.rows*((n+3)/4);
    auto stream=worker.stream;
    switch (m.type) {
    case GG_Q3_K:
        dense<GG_Q3_K><<<(waves+3)/4,128,0,stream>>>(m,stride,x,out,n);
        break;
    case GG_Q8_0:
        dense<GG_Q8_0><<<(waves+3)/4,128,0,stream>>>(m,stride,x,out,n);
        break;
    case GG_BF16:
        dense<GG_BF16><<<(waves+3)/4,128,0,stream>>>(m,stride,x,out,n);
        break;
    default: return -1;
    }
    return failed(hipGetLastError()) ? 1 : 0;
}

static int hc_mix(const Q4Matrix *hc,const float *normalized,int n,
                  float *out,float *injection) {
    if (n<1 || n>8 || hc[0].cols!=8192 || hc[1].cols!=256 || hc[1].rows!=8192) return -1;
    if (hc[0].type!=GG_Q3_K && hc[0].type!=GG_Q8_0 && hc[0].type!=GG_BF16) return -1;
    if (hc[1].type!=GG_Q3_K && hc[1].type!=GG_Q8_0 && hc[1].type!=GG_BF16) return -1;
    if (!worker.ready()) return 1;
    Q4Matrix down=hc[0],up=hc[1];
    if (resident(down) || resident(up)) return 1;
    size_t xf=(size_t)n*8192;
    float *d_x=worker.device;
    float *d_low=d_x+xf;
    float *d_act=d_low+(size_t)n*260;
    float *d_gates=d_act+(size_t)n*256;
    float *d_out=d_gates+(size_t)n*8192;
    float *d_inj=d_out+(size_t)n*2048;
    size_t staged=(size_t)n*8192;
    memcpy(worker.host,normalized,staged*sizeof(float));
    hipStream_t stream=worker.stream;
    if (failed(hipMemcpyAsync(d_x,worker.host,staged*sizeof(float),
                              hipMemcpyHostToDevice,stream))) return 1;
    if (dense_launch(down,d_x,d_low,n)) return 1;
    hc_prepare<<<(n*256+255)/256,256,0,stream>>>(d_low,d_act,d_inj,n);
    if (dense_launch(up,d_act,d_gates,n)) return 1;
    hc_apply<<<(n*2048+255)/256,256,0,stream>>>(d_x,d_gates,d_out,n);
    size_t result=(size_t)n*(2048+4);
    if (failed(hipGetLastError()) ||
        failed(hipMemcpyAsync(worker.host,d_out,result*sizeof(float),
                              hipMemcpyDeviceToHost,stream)) ||
        failed(hipStreamSynchronize(stream))) return 1;
    memcpy(out,worker.host,(size_t)n*2048*sizeof(float));
    memcpy(injection,worker.host+(size_t)n*2048,(size_t)n*4*sizeof(float));
    return 0;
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
    static const Q4Backend api={nullptr,q4hip::projections,q4hip::experts,
                                q4hip::delta_layer,q4hip::delta_copy,q4hip::delta_free,
                                q4hip::hc_mix};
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
