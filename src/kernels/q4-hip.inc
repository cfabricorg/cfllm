#include "q4-wave.h"
#include <cstdlib>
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
    if (n<1 || n>8 || hc[0].rows!=260 || hc[0].cols!=8192 || hc[1].cols!=256 || hc[1].rows!=8192) return -1;
    if (hc[0].type!=GG_Q3_K && hc[0].type!=GG_Q8_0 && hc[0].type!=GG_BF16) return -1;
    if (hc[1].type!=GG_Q3_K && hc[1].type!=GG_Q8_0 && hc[1].type!=GG_BF16) return -1;
    if (!worker.ready()) return 1;
    Q4Matrix down=hc[0],up=hc[1];
    int rc=resident(down);
    if (!rc) rc=resident(up);
    if (rc) return rc;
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

struct CopyTask { void *dst; const void *src; size_t bytes; };
static pthread_mutex_t copy_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t copy_ready=PTHREAD_COND_INITIALIZER;
static pthread_cond_t copy_done=PTHREAD_COND_INITIALIZER;
static CopyTask copy_tasks[8];
static int copy_count,copy_next,copy_remaining,copy_threads;
static pthread_once_t copy_once=PTHREAD_ONCE_INIT;

static void *copy_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&copy_lock);
        while (copy_next==copy_count) pthread_cond_wait(&copy_ready,&copy_lock);
        int i=copy_next++;
        CopyTask t=copy_tasks[i];
        pthread_mutex_unlock(&copy_lock);
        memcpy(t.dst,t.src,t.bytes);
        pthread_mutex_lock(&copy_lock);
        if (--copy_remaining==0) pthread_cond_signal(&copy_done);
        pthread_mutex_unlock(&copy_lock);
    }
    return nullptr;
}

static void copy_start(void) {
    for (int i=0;i<4;i++) {
        pthread_t id;
        if (pthread_create(&id,nullptr,copy_worker,nullptr)==0) {
            pthread_detach(id);
            copy_threads++;
        }
    }
}

static void parallel_copy(CopyTask *tasks,int n) {
    if (n<=0) return;
    pthread_once(&copy_once,copy_start);
    if (copy_threads<=0) {
        for (int i=0;i<n;i++) memcpy(tasks[i].dst,tasks[i].src,tasks[i].bytes);
        return;
    }
    pthread_mutex_lock(&copy_lock);
    for (int i=0;i<n;i++) copy_tasks[i]=tasks[i];
    copy_count=n; copy_next=0; copy_remaining=n;
    pthread_cond_broadcast(&copy_ready);
    while (copy_remaining>0) pthread_cond_wait(&copy_done,&copy_lock);
    pthread_mutex_unlock(&copy_lock);
}

static pthread_mutex_t cache_lock=PTHREAD_MUTEX_INITIALIZER;
struct CacheEntry { int layer,id; uint64_t stamp; };
static int cache_enabled,cache_whole_layers,cache_capacity;
static size_t cache_component;
static unsigned char *cache_gate,*cache_up,*cache_down;
static unsigned char *cache_stage;
static size_t cache_stage_bytes,cache_stage_used;
static CacheEntry *cache_entries;
static uint64_t cache_stamp;

static int cache_slot_for(int layer,int id,int *slot_out,int *miss) {
    for (int i=0;i<cache_capacity;i++)
        if (cache_entries[i].layer==layer && cache_entries[i].id==id) {
            cache_entries[i].stamp=++cache_stamp;
            *slot_out=i;
            *miss=0;
            return 0;
        }
    int slot=-1;
    uint64_t oldest=UINT64_MAX;
    for (int i=0;i<cache_capacity;i++) {
        if (cache_entries[i].layer<0) { slot=i; break; }
        if (cache_entries[i].stamp<oldest) { oldest=cache_entries[i].stamp; slot=i; }
    }
    if (slot<0) return 1;
    cache_entries[slot]=(CacheEntry){layer,id,++cache_stamp};
    *slot_out=slot;
    *miss=1;
    return 0;
}

static int cache_upload(int slot,int id,const Q4Matrix *banks) {
    int hg=gg_row_bytes(banks[0].type,banks[0].cols);
    int hu=gg_row_bytes(banks[1].type,banks[1].cols);
    int hd=gg_row_bytes(banks[2].type,banks[2].cols);
    if (banks[0].rows!=512 || banks[1].rows!=512 || banks[2].rows!=2048 ||
        (size_t)hg*512!=cache_component || (size_t)hu*512!=cache_component ||
        (size_t)hd*2048!=cache_component) return 1;
    size_t expert=cache_component*3;
    if (!cache_stage || expert>cache_stage_bytes) return 1;
    if (cache_stage_used+expert>cache_stage_bytes) {
        if (failed(hipStreamSynchronize(worker.stream))) return 1;
        cache_stage_used=0;
    }
    unsigned char *stage=cache_stage+cache_stage_used;
    size_t half=cache_component/2;
    CopyTask jobs[6]={
        {stage,banks[0].data+(long)id*512*hg,half},
        {stage+half,banks[0].data+(long)id*512*hg+half,cache_component-half},
        {stage+cache_component,banks[1].data+(long)id*512*hu,half},
        {stage+cache_component+half,banks[1].data+(long)id*512*hu+half,cache_component-half},
        {stage+2*cache_component,banks[2].data+(long)id*2048*hd,half},
        {stage+2*cache_component+half,banks[2].data+(long)id*2048*hd+half,cache_component-half}
    };
    parallel_copy(jobs,6);
    auto stream=worker.stream;
    size_t off=(size_t)slot*cache_component;
    if (failed(hipMemcpyAsync(cache_gate+off,stage,cache_component,hipMemcpyHostToDevice,stream)) ||
        failed(hipMemcpyAsync(cache_up+off,stage+cache_component,cache_component,hipMemcpyHostToDevice,stream)) ||
        failed(hipMemcpyAsync(cache_down+off,stage+2*cache_component,cache_component,hipMemcpyHostToDevice,stream)))
        return 1;
    cache_stage_used+=expert;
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
    auto stream=worker.stream;
    if (count>1) {
        DenseBatch b{};
        b.count=count; b.n=n; b.x=worker.device;
        int waves=0;
        for (int i=0;i<count;i++) {
            b.m[i]=m[i];
            b.stride[i]=gg_row_bytes(m[i].type,cols);
            b.out[i]=worker.device+Worker::inputs+offset;
            b.wave_off[i]=waves;
            waves+=m[i].rows*((n+3)/4);
            offset+=m[i].rows*n;
        }
        b.total_waves=waves;
        dense_batch<<<(waves+3)/4,128,0,stream>>>(b);
        if (failed(hipGetLastError())) {
            failed(hipStreamSynchronize(stream));
            return 1;
        }
    } else {
        for (int i=0;i<count;i++) {
            float *y=worker.device+Worker::inputs+offset;
            if (dense_launch(m[i],worker.device,y,n)) {
                failed(hipStreamSynchronize(worker.stream));
                return 1;
            }
            offset+=m[i].rows*n;
        }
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

static int cache_experts(int layer,const Q4Matrix *banks,const float *x,int n,
                         const int *ids,const int *widths,const float *weights,float *out) {
    if (!cache_enabled || layer<cache_whole_layers || cache_capacity<64) return 1;
    if (n<1 || n>8) return 1;
    if (!worker.ready()) return 1;
    cache_stage_used=0;
    Routes routes{};
    for (int t=0;t<n;t++) {
        if (widths[t]<1 || widths[t]>8) return 1;
        routes.widths[t]=widths[t];
        for (int j=0;j<widths[t];j++) {
            int idx=t*8+j,id=ids[idx];
            if (id<0 || id>=banks[0].banks) return 1;
            int slot,miss;
            if (cache_slot_for(layer,id,&slot,&miss)) return 1;
            if (miss && cache_upload(slot,id,banks)) return 1;
            routes.ids[idx]=slot;
            routes.weights[idx]=weights[idx];
        }
    }
    if (begin(x,n*2048)) return 1;
    float *result=worker.device+Worker::inputs,*hidden=result+n*2048;
    auto stream=worker.stream;
    if (banks[0].type==GG_IQ4_XS) {
        gate_up<GG_IQ4_XS><<<n*8*512/4,128,0,stream>>>(cache_gate,cache_up,worker.device,hidden,routes);
        down<GG_IQ4_XS><<<n*2048/4,128,0,stream>>>(cache_down,hidden,result,routes);
    } else if (banks[0].type==GG_Q3_K) {
        gate_up<GG_Q3_K><<<n*8*512/4,128,0,stream>>>(cache_gate,cache_up,worker.device,hidden,routes);
        down<GG_Q3_K><<<n*2048/4,128,0,stream>>>(cache_down,hidden,result,routes);
    } else return 1;
    if (finish(n*2048)) return 1;
    memcpy(out,worker.host,n*2048*sizeof(float));
    return 0;
}

static int linear_attn(void *state,const Q4Matrix *m,const void *filter,
                       const float *norm,const double *slope,const float *dt,
                       const float *x,int n,float *out) {
    if (n<1 || n>8) return 1;
    static const int rows[5]={8192,4096,32,32,2048};
    static const int cols[5]={2048,2048,2048,2048,4096};
    for (int i=0;i<5;i++)
        if (m[i].rows!=rows[i] || m[i].cols!=cols[i] || m[i].banks!=1) return -1;
    for (int i=0;i<6;i++) {
        int t=i==0 ? m[0].type : i==1 ? m[1].type : i==2 ? m[2].type :
              i==3 ? m[3].type : i==4 ? m[4].type : GG_Q3_K;
        if (t!=GG_Q3_K && t!=GG_Q8_0 && t!=GG_BF16) return -1;
    }
    if (!worker.ready()) return 1;
    float *dev_state;
    pthread_mutex_lock(&delta_lock);
    int bad=delta_ensure_locked(state,&dev_state);
    pthread_mutex_unlock(&delta_lock);
    if (bad) return bad;
    Q4Matrix mm[5];
    for (int i=0;i<5;i++) {
        mm[i]=m[i];
        if (resident(mm[i])) return 1;
    }
    void *dev_filter;
    if (hip_resident(filter,8192L*4*2,budget,&dev_filter,upload)) return 1;
    size_t xf=(size_t)n*2048,qkvf=(size_t)n*8192,zf=(size_t)n*4096;
    size_t abf=(size_t)n*32,ctxf=(size_t)n*4096,finalf=(size_t)n*2048;
    float *d_x=worker.device;
    float *d_qkv=d_x+xf;
    float *d_z=d_qkv+qkvf;
    float *d_a=d_z+zf;
    float *d_b=d_a+abf;
    float *d_alpha=d_b+abf;
    float *d_beta=d_alpha+abf;
    float *d_norm=d_beta+abf;
    float *d_dt=d_norm+128;
    double *d_slope=(double *)(d_dt+32);
    float *d_ctx=(float *)(d_slope+32);
    float *d_final=d_ctx+ctxf;
    float *h=worker.host;
    memcpy(h,x,xf*sizeof(float));
    memcpy(h+xf,norm,128*sizeof(float));
    memcpy(h+xf+128,dt,32*sizeof(float));
    memcpy(h+xf+160,slope,32*sizeof(double));
    hipStream_t stream=worker.stream;
    if (failed(hipMemcpyAsync(d_x,h,xf*sizeof(float),hipMemcpyHostToDevice,stream)) ||
        failed(hipMemcpyAsync(d_norm,h+xf,(128+32+64)*sizeof(float),hipMemcpyHostToDevice,stream)))
        return 1;
    DenseBatch b{};
    b.count=4; b.n=n; b.x=d_x;
    float *outs[4]={d_qkv,d_z,d_a,d_b};
    int waves=0;
    for (int i=0;i<4;i++) {
        b.m[i]=mm[i];
        b.stride[i]=gg_row_bytes(mm[i].type,cols[i]);
        b.out[i]=outs[i];
        b.wave_off[i]=waves;
        waves+=mm[i].rows*((n+3)/4);
    }
    b.total_waves=waves;
    dense_batch<<<(waves+3)/4,128,0,stream>>>(b);
    delta_rates<<<(n*32+255)/256,256,0,stream>>>(d_a,d_b,d_dt,d_slope,d_alpha,d_beta,n);
    for (int t=0;t<n;t++) {
        float *qkv=d_qkv+(size_t)t*8192,*z=d_z+(size_t)t*4096,*ctx=d_ctx+(size_t)t*4096;
        delta_conv<<<32,256,0,stream>>>(qkv,(const unsigned short *)dev_filter,dev_state,qkv);
        delta_mem<<<256,128,0,stream>>>(qkv,dev_state+DELTA_HISTORY_FLOATS,
                                        d_alpha+(size_t)t*32,d_beta+(size_t)t*32,ctx,1);
        delta_gate<<<32,32,0,stream>>>(ctx,z,d_norm);
    }
    if (dense_launch(mm[4],d_ctx,d_final,n)) return 1;
    if (failed(hipGetLastError()) ||
        failed(hipMemcpyAsync(worker.host,d_final,finalf*sizeof(float),
                              hipMemcpyDeviceToHost,stream)) ||
        failed(hipStreamSynchronize(stream))) return 1;
    memcpy(out,worker.host,finalf*sizeof(float));
    return 0;
}

static int moe_shared(int layer,const Q4Matrix *banks,const Q4Matrix *shared,
                      const float *x,int n,const int *ids,const int *widths,
                      const float *weights,const float *shared_input,
                      const float *shared_logit,float *out) {
    if (n<1 || n>8) return 1;
    if (shared->rows!=2048 || shared->cols!=512 || shared->banks!=1) return -1;
    if (shared->type!=GG_Q3_K && shared->type!=GG_Q8_0 && shared->type!=GG_BF16) return -1;
    if (!worker.ready()) return 1;
    Routes routes{};
    Q4Matrix m[3];
    int use_cache=cache_enabled && layer>=cache_whole_layers;
    if (use_cache) {
        if (cache_capacity<64) return 1;
        cache_stage_used=0;
        for (int t=0;t<n;t++) {
            if (widths[t]<1 || widths[t]>8) return 1;
            routes.widths[t]=widths[t];
            for (int j=0;j<widths[t];j++) {
                size_t idx=(size_t)t*8+j;
                int id=ids[idx];
                if (id<0 || id>=banks[0].banks) return 1;
                int slot,miss;
                if (cache_slot_for(layer,id,&slot,&miss)) return 1;
                if (miss && cache_upload(slot,id,banks)) return 1;
                routes.ids[idx]=slot;
                routes.weights[idx]=weights[idx];
            }
        }
    } else {
        for (int t=0;t<n;t++) {
            if (widths[t]<1 || widths[t]>8) return 1;
            routes.widths[t]=widths[t];
            for (int j=0;j<widths[t];j++) {
                size_t idx=(size_t)t*8+j;
                if (ids[idx]<0 || ids[idx]>=banks[0].banks) return 1;
                routes.ids[idx]=ids[idx];
                routes.weights[idx]=weights[idx];
            }
        }
        for (int i=0;i<3;i++) {
            m[i]=banks[i];
            if (m[i].type!=banks[0].type ||
                (m[i].type!=GG_Q3_K && m[i].type!=GG_IQ4_XS) ||
                m[i].banks!=m[0].banks ||
                m[i].cols!=(i==2 ? 512 : 2048) || m[i].rows!=(i==2 ? 2048 : 512) ||
                resident(m[i])) return 1;
        }
    }
    Q4Matrix sm=*shared;
    if (resident(sm)) return 1;
    if (begin(x,n*2048)) return 1;
    float *result=worker.device+Worker::inputs;
    float *hidden=result+(size_t)n*2048;
    float *d_gate=result-64;
    float *d_a=d_gate-(size_t)n*512;
    float *d_y=hidden+(size_t)n*4096;
    float *h=worker.host+Worker::inputs;
    memcpy(h,shared_input,(size_t)n*512*sizeof(float));
    memcpy(h+(size_t)n*512,shared_logit,(size_t)n*sizeof(float));
    auto stream=worker.stream;
    if (failed(hipMemcpyAsync(d_a,h,(size_t)n*512*sizeof(float),hipMemcpyHostToDevice,stream)) ||
        failed(hipMemcpyAsync(d_gate,h+(size_t)n*512,(size_t)n*sizeof(float),
                              hipMemcpyHostToDevice,stream))) return 1;
    if (use_cache) {
        if (banks[0].type==GG_IQ4_XS) {
            gate_up<GG_IQ4_XS><<<n*8*512/4,128,0,stream>>>(cache_gate,cache_up,worker.device,hidden,routes);
            down<GG_IQ4_XS><<<n*2048/4,128,0,stream>>>(cache_down,hidden,result,routes);
        } else if (banks[0].type==GG_Q3_K) {
            gate_up<GG_Q3_K><<<n*8*512/4,128,0,stream>>>(cache_gate,cache_up,worker.device,hidden,routes);
            down<GG_Q3_K><<<n*2048/4,128,0,stream>>>(cache_down,hidden,result,routes);
        } else return 1;
    } else if (m[0].type==GG_IQ4_XS) {
        gate_up<GG_IQ4_XS><<<n*8*512/4,128,0,stream>>>(m[0].data,m[1].data,worker.device,hidden,routes);
        down<GG_IQ4_XS><<<n*2048/4,128,0,stream>>>(m[2].data,hidden,result,routes);
    } else {
        gate_up<GG_Q3_K><<<n*8*512/4,128,0,stream>>>(m[0].data,m[1].data,worker.device,hidden,routes);
        down<GG_Q3_K><<<n*2048/4,128,0,stream>>>(m[2].data,hidden,result,routes);
    }
    if (dense_launch(sm,d_a,d_y,n)) return 1;
    moe_combine<<<(n*2048+255)/256,256,0,stream>>>(result,d_y,d_gate,n);
    if (finish(n*2048)) return 1;
    memcpy(out,worker.host,(size_t)n*2048*sizeof(float));
    return 0;
}

static int moe_layer(int layer,const Q4Matrix *banks,const float *x,int n,
                     const int *ids,const int *widths,const float *weights,float *out) {
    if (!cache_enabled || layer<cache_whole_layers)
        return experts(banks,x,n,ids,widths,weights,out);
    // Staging and slots are shared across worker streams. Hold them until
    // the last kernel has consumed its routes, including on early errors.
    pthread_mutex_lock(&cache_lock);
    int rc=cache_experts(layer,banks,x,n,ids,widths,weights,out);
    if (rc) {
        if (worker.stream) failed(hipStreamSynchronize(worker.stream));
        for (int i=0;i<cache_capacity;i++) cache_entries[i].layer=-1;
    }
    pthread_mutex_unlock(&cache_lock);
    return rc;
}
}

extern "C" const Q4Backend *cfllm_q4_hip_v3(long dense_bytes,const long *bytes,int workers,int *layers) {
    static const Q4Backend api={nullptr,q4hip::projections,q4hip::experts,
                                q4hip::delta_layer,q4hip::delta_copy,q4hip::delta_free,
                                q4hip::hc_mix,q4hip::moe_layer,q4hip::linear_attn,
                                q4hip::moe_shared};
    size_t available,total;
    if (failed(hipSetDevice(0)) || failed(hipMemGetInfo(&available,&total))) return nullptr;
    // Leave space for every worker, ROCm runtime allocations and
    // fragmentation. A fixed reserve keeps large projection uploads
    // (for example the output head) from failing near the limit.
    size_t reserve=(1UL<<30)+workers*(Worker::inputs+Worker::outputs)*sizeof(float);
    if (available<=reserve) return nullptr;
    budget=available-reserve;
    size_t available_for_layers=budget>(size_t)dense_bytes ? budget-dense_bytes : 0;
    int supported=0;
    size_t total_layer_bytes=0;
    while (supported<40 && bytes[supported]>0) {
        total_layer_bytes+=(size_t)bytes[supported];
        supported++;
    }
    *layers=0;
    if (total_layer_bytes && total_layer_bytes<=available_for_layers) {
        *layers=supported;
        return &api;
    }
    const char *cache_env=getenv("CFLLM_HIP_EXPERT_CACHE_MIB");
    size_t cache_bytes=cache_env ? (size_t)atoi(cache_env)*(1UL<<20) : (512UL<<20);
    int cache_ok=supported>0 && cache_bytes>0 && cache_bytes<available_for_layers;
    if (cache_ok) {
        size_t layer_budget=available_for_layers-cache_bytes;
        size_t remaining=layer_budget;
        while (*layers<supported && bytes[*layers]>0 && (size_t)bytes[*layers]<=remaining) {
            remaining-=(size_t)bytes[*layers];
            ++*layers;
        }
        cache_ok=*layers>0 && *layers<supported;
        long first=*layers<supported ? bytes[*layers] : 0;
        for (int l=*layers;cache_ok && l<supported;l++)
            if (bytes[l]!=first || first<=0 || first%768) cache_ok=0;
        if (cache_ok) {
            size_t per_expert=(size_t)first/256;
            q4hip::cache_component=per_expert/3;
            q4hip::cache_capacity=(int)(cache_bytes/per_expert);
            if (q4hip::cache_capacity<64) cache_ok=0;
            else {
                size_t region=(size_t)q4hip::cache_capacity*q4hip::cache_component;
                q4hip::cache_stage_bytes=16UL<<20;
                int stage_ok=hipHostMalloc((void **)&q4hip::cache_stage,
                                           q4hip::cache_stage_bytes,0)==hipSuccess;
                if (!stage_ok ||
                    hipMalloc((void **)&q4hip::cache_gate,region)!=hipSuccess ||
                    hipMalloc((void **)&q4hip::cache_up,region)!=hipSuccess ||
                    hipMalloc((void **)&q4hip::cache_down,region)!=hipSuccess) {
                    if (q4hip::cache_stage) { failed(hipHostFree(q4hip::cache_stage)); q4hip::cache_stage=nullptr; }
                    if (q4hip::cache_gate) failed(hipFree(q4hip::cache_gate));
                    if (q4hip::cache_up) failed(hipFree(q4hip::cache_up));
                    if (q4hip::cache_down) failed(hipFree(q4hip::cache_down));
                    q4hip::cache_gate=q4hip::cache_up=q4hip::cache_down=nullptr;
                    cache_ok=0;
                } else {
                    q4hip::cache_entries=(q4hip::CacheEntry *)calloc((size_t)q4hip::cache_capacity,sizeof(q4hip::CacheEntry));
                    if (!q4hip::cache_entries) {
                        if (q4hip::cache_stage) { failed(hipHostFree(q4hip::cache_stage)); q4hip::cache_stage=nullptr; }
                        failed(hipFree(q4hip::cache_gate)); failed(hipFree(q4hip::cache_up)); failed(hipFree(q4hip::cache_down));
                        q4hip::cache_gate=q4hip::cache_up=q4hip::cache_down=nullptr;
                        cache_ok=0;
                    } else {
                        for (int i=0;i<q4hip::cache_capacity;i++) q4hip::cache_entries[i].layer=-1;
                        q4hip::cache_whole_layers=*layers;
                        budget-=3*region;
                        q4hip::cache_enabled=1;
                        *layers=supported;
                    }
                }
            }
        }
    }
    if (!q4hip::cache_enabled) {
        *layers=0;
        size_t remaining=available_for_layers;
        while (*layers<supported && bytes[*layers]>0 && (size_t)bytes[*layers]<=remaining) {
            remaining-=(size_t)bytes[*layers];
            ++*layers;
        }
    }
    return &api;
}
