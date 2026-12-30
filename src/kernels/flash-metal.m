#import <Metal/Metal.h>
#include "flash-metal.h"
#include "ggml.h"
#include <unistd.h>
#include <time.h>

static _Thread_local FlashMetalStats *stats;
static void profile(FlashMetalStats *sample) { stats=sample; }
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9; }

typedef id<MTLBuffer> Buffer;
typedef id<MTLComputePipelineState> Pipeline;
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static Pipeline packed[15][FLASH_METAL_ROWS+1],recurrentRow;
static NSMutableDictionary<NSValue *,Buffer> *views;
static Buffer mapped;
static id<MTLCommandBuffer> prefetch;
static uintptr_t start;
static size_t size;

static Buffer weights(const void *p,size_t bytes,NSUInteger *offset) {
    uintptr_t addr=(uintptr_t)p, mask=getpagesize()-1;
    if (addr<start || bytes>size || addr-start>size-bytes) return nil;
    if (mapped) {
        *offset=addr-start;
        return mapped;
    }
    *offset=addr&mask;
    NSValue *key=[NSValue valueWithPointer:p];
    double startLock=stats ? now() : 0;
    @synchronized(views) {
        if (stats) {
            stats->view_locks++;
            stats->view_s+=now()-startLock;
        }
        Buffer b=views[key];
        if (!b) {
            b=[gpu newBufferWithBytesNoCopy:(void *)(addr-*offset)
                length:(bytes+*offset+mask)&~mask options:MTLResourceStorageModeShared deallocator:nil];
            if (b) views[key]=b;
        }
        return b.length>=bytes+*offset ? b : nil;
    }
}

static Buffer scratch(NSString *key,size_t bytes) {
    NSMutableDictionary *d=NSThread.currentThread.threadDictionary;
    Buffer b=d[key];
    if (b.length<bytes) {
        b=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b) d[key]=b;
    }
    return b;
}

static void launch_groups(id<MTLComputeCommandEncoder> enc,Pipeline pipe,int threads,int width) {
    if (stats) stats->dispatches++;
    [enc setComputePipelineState:pipe];
    [enc dispatchThreadgroups:MTLSizeMake((threads+width-1)/width,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
}

static void launch(id<MTLComputeCommandEncoder> enc,Pipeline pipe,int threads) {
    launch_groups(enc,pipe,threads,128);
}

static int finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc) {
    if (!enc) return 1;
    [enc endEncoding];
    double begin=stats ? now() : 0;
    [cmd commit];
    double submitted=stats ? now() : 0;
    [cmd waitUntilCompleted];
    if (stats) {
        stats->waits++;
        stats->commands++;
        stats->commit_s+=submitted-begin;
        stats->wait_s+=now()-submitted;
        double start=cmd.GPUStartTime,end=cmd.GPUEndTime;
        if (start>0 && end>=start) {
            stats->timestamps++;
            stats->gpu_s+=end-start;
            if (stats->last_end && start>stats->last_end) stats->gap_s+=start-stats->last_end;
            stats->last_end=end;
        }
    }
    if (cmd.status==MTLCommandBufferStatusCompleted) return 0;
    NSLog(@"Flash Metal failed: %@",cmd.error);
    return 1;
}

typedef id<MTLComputeCommandEncoder> Encoder;
static Pipeline swiglu,conv,coefficients,normalize,residual,prepare,attend,mergeAttention,peak;

static int bind_weight(Encoder enc,const FlashMatrix *m,int index) {
    NSUInteger offset;
    Buffer w=weights(m->data,(size_t)m->stride*m->rows,&offset);
    if (!w) return 1;
    [enc setBuffer:w offset:offset atIndex:index];
    return 0;
}

// Only matrix inputs need physical padding. Padded token columns are
// independent and the projection never stores them.
static int input_rows(int n) {
    return n>=5 && n<8 ? 8 : n;
}

static int rows_per_simd(int type,int n) {
    // Packed K formats amortize unpacking across a single 8-token
    // fragment. Q8_0 is faster with dot products through twelve rows.
    if (n>12 || (n>=5 && type!=GG_Q8_0)) return 16;
    return type==GG_Q6_K && n<=2 ? 2 : 4;
}

static int encode_rows_at(Encoder enc,const FlashMatrix *m,Buffer x,Buffer out,int n,int first,int dst) {
    if (!x || !out || m->type<0 || m->type>14 || !packed[m->type][n] ||
        m->cols%256 || bind_weight(enc,m,0)) return 1;
    unsigned shape[4]={m->rows,m->cols,m->stride,1};
    [enc setBuffer:x offset:first*m->cols*4 atIndex:1];
    [enc setBuffer:out offset:dst*4 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    int group=rows_per_simd(m->type,n);
    if (m->rows%group || x.length<(first+input_rows(n))*m->cols*4UL) return 1;
    launch_groups(enc,packed[m->type][n],m->rows/group*32,64);
    return 0;
}

static int encode_rows(Encoder enc,const FlashMatrix *m,Buffer x,Buffer out,int n) {
    return encode_rows_at(enc,m,x,out,n,0,0);
}

// Consecutive projections share one dispatch when their GGUF format
// matches. Mixed formats and per-matrix Metal views retain separate jobs.
static int projections(Encoder enc,Buffer x,Buffer out,int n,const FlashMatrix **mat,int count) {
    if (!x || !out || count<1 || count>4) return 1;
    int dst=0;
    for (int i=0;i<count;) {
        const FlashMatrix *m=mat[i];
        int end=i+1;
        while (mapped && end<count && mat[end]->type==m->type &&
               mat[end]->cols==m->cols && mat[end]->stride==m->stride) end++;
        if (end==i+1) {
            if (encode_rows_at(enc,m,x,out,n,0,dst)) return 1;
            dst+=m->rows*n;
        } else {
            if (m->type<0 || m->type>14 || !packed[m->type][n] || m->cols%256) return 1;
            unsigned jobs[5][4]={{0,m->cols,m->stride,end-i}};
            int group=rows_per_simd(m->type,n);
            if (x.length<input_rows(n)*m->cols*4UL) return 1;
            unsigned groups=0;
            for (int j=i;j<end;j++) {
                const FlashMatrix *p=mat[j];
                NSUInteger off;
                if (p->rows%group || !weights(p->data,(size_t)p->stride*p->rows,&off) ||
                    off%16 || off/16>UINT32_MAX) return 1;
                unsigned *job=jobs[j-i+1];
                job[1]=groups;
                groups+=p->rows/group;
                job[0]=groups;
                job[2]=off/16;
                job[3]=dst;
                dst+=p->rows*n;
            }
            [enc setBuffer:mapped offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBytes:jobs length:(end-i+1)*sizeof(jobs[0]) atIndex:3];
            launch_groups(enc,packed[m->type][n],groups*32,64);
        }
        i=end;
    }
    return 0;
}

static Buffer stage(const float *x,int n,int cols) {
    int count=n*cols;
    Buffer b=scratch(@"cfllm.flash.input",input_rows(n)*cols*4);
    if (b) memcpy(b.contents,x,count*4);
    return b;
}

static int project(int type,const void *data,const unsigned char *scales,float factor,
                   int rows,int cols,const float *x,float *out,int n) {
    @autoreleasepool {
        if ((n<1 || n>8) || rows<1 || rows>262208 || cols<1 ||
            cols>32768 || scales || factor!=1) return 1;
        FlashMatrix m={data,type,cols,rows,1,(int)gg_row_bytes(type,cols)};
        Buffer input=stage(x,n,cols);
        Buffer result=scratch(@"cfllm.flash.result",n*rows*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        if (encode_rows(enc,&m,input,result,n) || finish(cmd,enc)) return 1;
        memcpy(out,result.contents,n*rows*4);
        return 0;
    }
}

static int qkv(const FlashLayer *b,const float *x,float *q,float *k,float *v,int n) {
    @autoreleasepool {
        Buffer input=stage(x,n,b->q.cols);
        Buffer query=scratch(@"cfllm.flash.q",n*b->q.rows*4);
        Buffer key=scratch(@"cfllm.flash.k",n*b->k.rows*4);
        Buffer value=scratch(@"cfllm.flash.v",n*b->v.rows*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        if (encode_rows(enc,&b->q,input,query,n) || encode_rows(enc,&b->k,input,key,n) ||
            encode_rows(enc,&b->v,input,value,n) || finish(cmd,enc)) return 1;
        memcpy(q,query.contents,n*b->q.rows*4);
        memcpy(k,key.contents,n*b->k.rows*4);
        memcpy(v,value.contents,n*b->v.rows*4);
        return 0;
    }
}

static int encode_feed(Encoder enc,const FlashLayer *b,Buffer input,Buffer result,int n) {
    int count=n*b->gate.rows;
    Buffer pair=scratch(@"cfllm.flash.pair",count*8);
    Buffer hidden=scratch(@"cfllm.flash.hidden",input_rows(n)*b->gate.rows*4);
    const FlashMatrix *mat[]={&b->gate,&b->up};
    if (!hidden || projections(enc,input,pair,n,mat,2)) return 1;
    [enc setBuffer:pair offset:0 atIndex:0];
    [enc setBuffer:pair offset:count*4 atIndex:1];
    [enc setBuffer:hidden offset:0 atIndex:2];
    launch(enc,swiglu,count);
    return encode_rows(enc,&b->down,hidden,result,n);
}

static int feed(const FlashLayer *b,const float *x,float *out,int n) {
    @autoreleasepool {
        Buffer input=stage(x,n,b->gate.cols);
        Buffer result=scratch(@"cfllm.flash.result",n*b->down.rows*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        if (encode_feed(enc,b,input,result,n) || finish(cmd,enc)) return 1;
        memcpy(out,result.contents,n*b->down.rows*4);
        return 0;
    }
}

// Reserve two extra banks per worker. The first is immutable zero state,
// the second holds intermediate rows that need no checkpoint.
enum { bankBytes=(3*8192+4096*128)*4 };
static void *workspace(long bytes,void **handle) {
    if (bytes<=0 || bytes%4 || bytes+2*bankBytes>gpu.maxBufferLength ||
        bytes+2*bankBytes>UINT32_MAX*4ULL) return NULL;
    @autoreleasepool {
        Buffer b=[gpu newBufferWithLength:bytes+2*bankBytes options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        memset((char *)b.contents+bytes,0,bankBytes);
        *handle=(__bridge_retained void *)b;
        return b.contents;
    }
}

static void release_workspace(void *handle) {
    if (handle) CFRelease(handle);
}

// Give the shaders word offsets for all live and saved states. Fall back
// to staging for host allocations and contexts larger than a Metal buffer.
static int encode_recurrent(Encoder enc,const FlashLayer *b,Buffer input,Buffer result,Buffer banks,
                            const float *history,
                     float *const *next,int pos,int n,int shared) {
    @autoreleasepool {
        if (n<1 || n>FLASH_METAL_ROWS) return 1;
        if (!banks) return 1;
        uint32_t plan[FLASH_METAL_ROWS+3]={(uint32_t)n};
        if (shared) {
            uintptr_t base=(uintptr_t)banks.contents;
            NSUInteger limit=banks.length-2*bankBytes;
            plan[FLASH_METAL_ROWS+2]=(limit+bankBytes)/4;
            for (int i=0;i<=n;i++) {
                const float *p=i ? next[i-1] : pos ? history : NULL;
                uintptr_t off=p ? (uintptr_t)p-base : limit+(i ? bankBytes : 0);
                if (p && (off>limit-bankBytes || off%4)) return 1;
                plan[i+1]=off/4;
            }
        } else {
            for (int i=0;i<=n;i++) plan[i+1]=i*(bankBytes/4);
            if (pos) memcpy(banks.contents,history,bankBytes);
            else memset(banks.contents,0,bankBytes);
        }
        Buffer q=scratch(@"cfllm.flash.q",n*(8192+4096+64)*4);
        Buffer params=scratch(@"cfllm.flash.params",n*128*4);
        Buffer up=scratch(@"cfllm.flash.up",input_rows(n)*4096*4);
        if (!params || !up) return 1;
        const FlashMatrix *mat[]={&b->q,&b->z,&b->beta,&b->alpha};
        if (projections(enc,input,q,n,mat,4)) return 1;
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:banks offset:0 atIndex:1];
        [enc setBytes:plan length:sizeof(plan) atIndex:2];
        if (bind_weight(enc,&b->conv,3)) return 1;
        launch(enc,conv,8192);
        [enc setBuffer:q offset:n*12288*4 atIndex:1];
        [enc setBuffer:q offset:n*(12288+32)*4 atIndex:2];
        if (bind_weight(enc,&b->dt,3) || bind_weight(enc,&b->decay,4)) return 1;
        [enc setBuffer:params offset:0 atIndex:5];
        launch(enc,coefficients,n*1024);
        [enc setBuffer:banks offset:0 atIndex:0];
        [enc setBuffer:q offset:0 atIndex:1];
        [enc setBuffer:up offset:0 atIndex:2];
        [enc setBuffer:params offset:0 atIndex:3];
        [enc setBytes:plan length:sizeof(plan) atIndex:4];
        launch(enc,recurrentRow,4096*32);
        [enc setBuffer:up offset:0 atIndex:0];
        if (bind_weight(enc,&b->qn,1)) return 1;
        [enc setBuffer:params offset:0 atIndex:2];
        [enc setBuffer:q offset:n*8192*4 atIndex:3];
        launch(enc,normalize,n*1024);
        return encode_rows(enc,&b->o,up,result,n);
    }
}

static int recurrent(const FlashLayer *b,const float *x,float *out,const float *history,
                     float **next,int pos,int n,void *handle) {
    @autoreleasepool {
        Buffer banks=handle ? (__bridge Buffer)handle : scratch(@"cfllm.flash.states",(n+1)*bankBytes);
        Buffer input=stage(x,n,b->q.cols);
        Buffer result=scratch(@"cfllm.flash.result",n*b->o.rows*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        if (encode_recurrent(enc,b,input,result,banks,history,next,pos,n,handle!=NULL) ||
            finish(cmd,enc)) return 1;
        if (!handle) for (int i=0;i<n;i++) if (next[i])
            memcpy(next[i],(char *)banks.contents+(i+1)*bankBytes,bankBytes);
        memcpy(out,result.contents,n*b->o.rows*4);
        return 0;
    }
}

static int add_norm(Encoder enc,Buffer x,Buffer delta,Buffer h,const FlashMatrix *weight,
                    int width,int n,int add) {
    unsigned config[3]={width,add,weight!=NULL};
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:delta offset:0 atIndex:1];
    [enc setBuffer:h offset:0 atIndex:2];
    if (weight) {
        if (bind_weight(enc,weight,3)) return 1;
    } else [enc setBuffer:h offset:0 atIndex:3];
    [enc setBytes:config length:sizeof(config) atIndex:4];
    launch(enc,residual,n*128);
    return 0;
}

static int encode_attention(Encoder enc,const FlashLayer *b,Buffer h,Buffer delta,
                            Buffer banks,unsigned short *kv,Buffer angles,int pos,int n) {
    NSUInteger offset=(uintptr_t)kv-(uintptr_t)banks.contents;
    if (offset>banks.length || (pos+n)*4096UL>banks.length-offset) return 1;
    Buffer query=scratch(@"cfllm.flash.q",n*(8192+2048)*4);
    Buffer a=scratch(@"cfllm.flash.attn",input_rows(n)*4096*4);
    const FlashMatrix *mat[]={&b->q,&b->k,&b->v};
    if (!a || projections(enc,h,query,n,mat,3)) return 1;
    [enc setBuffer:query offset:0 atIndex:0];
    [enc setBuffer:query offset:n*8192*4 atIndex:1];
    [enc setBuffer:query offset:n*9216*4 atIndex:2];
    [enc setBuffer:banks offset:offset+pos*4096UL atIndex:3];
    if (bind_weight(enc,&b->qn,4) || bind_weight(enc,&b->kn,5)) return 1;
    [enc setBuffer:angles offset:0 atIndex:6];
    launch(enc,prepare,n*20*32);
    [enc setBuffer:banks offset:offset atIndex:1];
    // Each partition stores 64 float4 numerator vectors and one peak/mass pair.
    unsigned splits=n==1 && pos>=512 ? 4 : 1;
    unsigned scan[]={pos,splits};
    Buffer partials=splits>1 ? scratch(@"cfllm.flash.partials",16*splits*65*16) : a;
    if (!partials) return 1;
    [enc setBuffer:partials offset:0 atIndex:2];
    [enc setBytes:scan length:sizeof(scan) atIndex:3];
    launch_groups(enc,attend,n*16*splits*256,256);
    if (splits>1) {
        [enc setBuffer:partials offset:0 atIndex:1];
        [enc setBuffer:a offset:0 atIndex:2];
        launch(enc,mergeAttention,16*32);
    }
    return encode_rows(enc,&b->o,a,delta,n);
}

static int layers(const Flash *model,const FlashMetalState *states,float *x,
                  const float *angles,int pos,int n,void *handle,
                  float *hidden,float *scores,int predictions,int *pick) {
    @autoreleasepool {
        const FlashLayer *layers=model->layer;
        int d=layers->norm.cols, bytes=n*d*4;
        Buffer banks=(__bridge Buffer)handle;
        Buffer stream=scratch(@"cfllm.flash.stream",bytes);
        Buffer h=scratch(@"cfllm.flash.norm",input_rows(n)*d*4);
        Buffer delta=scratch(@"cfllm.flash.result",bytes);
        Buffer rotary=stage(angles,n,64);
        if (!banks || !stream || !h || !delta || !rotary) return 1;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        memcpy(stream.contents,x,bytes);
        for (int i=0;i<32;i++) {
            const FlashLayer *b=layers+i;
            if (add_norm(enc,stream,delta,h,&b->norm,d,n,i!=0)) return 1;
            if (b->conv.data) {
                if (encode_recurrent(enc,b,h,delta,banks,states[i].history,states[i].next,pos,n,1)) return 1;
            } else if (encode_attention(enc,b,h,delta,banks,states[i].kv,rotary,pos,n)) return 1;
            if (add_norm(enc,stream,delta,h,&b->ffn,d,n,1) ||
                encode_feed(enc,b,h,delta,n)) return 1;
        }
        if (add_norm(enc,stream,delta,h,predictions ? &model->final : NULL,d,n,1)) return 1;
        if (predictions) {
            // Prompt tiles need only the last row. Verification uses all
            // four. Preserve normalized hidden rows for output adapters.
            int first=n-predictions;
            int size=predictions*model->out.rows*4;
            Buffer logits=scratch(@"cfllm.flash.logits",size);
            if (encode_rows_at(enc,&model->out,h,logits,predictions,first,0)) return 1;
            if (pick) {
                if (model->out.rows%256) return 1;
                unsigned groups=model->out.rows/256,total=groups*predictions;
                Buffer peaks=scratch(@"cfllm.flash.peaks",total*2*sizeof(int));
                if (!peaks) return 1;
                [enc setBuffer:logits offset:0 atIndex:0];
                [enc setBuffer:peaks offset:0 atIndex:1];
                [enc setBytes:&total length:sizeof(total) atIndex:2];
                launch(enc,peak,total*32);
                if (finish(cmd,enc)) return 1;
                // Groups are in vocabulary order. Keep the first equal maximum.
                const int *pairs=peaks.contents;
                for (int i=0;i<predictions;i++,pairs+=2*groups) {
                    unsigned best=0;
                    for (unsigned j=1;j<groups;j++)
                        if (pairs[2*j]>pairs[2*best]) best=j;
                    if (pairs[2*best]==INT32_MAX) return 1;
                    pick[i]=best*256+pairs[2*best+1];
                }
            } else {
                if (finish(cmd,enc)) return 1;
                memcpy(scores,logits.contents,size);
            }
            memcpy(hidden,(char *)h.contents+first*d*4,predictions*d*4);
        } else {
            if (finish(cmd,enc)) return 1;
            memcpy(x,stream.contents,bytes);
        }
        return 0;
    }
}

static void close_model(void) {
    // A session can close before the first prompt (including load errors).
    [prefetch waitUntilCompleted];
    prefetch=nil;
    mapped=nil;
    views=nil;
    size=0;
}

static int open_packed(void *map,long bytes,const int *hist) {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        queue=[gpu newCommandQueue];
        if (!queue || !map || bytes<=0) return 0;
        NSError *err=nil;
        NSMutableString *src=[NSMutableString stringWithString:@"#define CFABRIC_MLX 1\n"];
        int index=0;
        for (NSString *name in @[@"read",@"delta",@"swiglu",@"conv",@"peak"]) {
            NSString *file=[NSString stringWithFormat:@"build/flash-%@.metal",name];
            NSString *code=[NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:&err];
            if (!code) { NSLog(@"%@",err); return 0; }
            int local=index<2 || [name isEqualToString:@"peak"];
            if (local) {
                if (![code containsString:@"CFABRIC_MLX_THREAD_ARGS"]) {
                    NSLog(@"Rebuild CFabric and regenerate the Chapel Metal kernels");
                    return 0;
                }
                [src appendString:@"#define CFABRIC_MLX_THREAD_ARGS 1\n"];
            }
            [src appendFormat:@"#define cf_mlx_%d cf_%@\n%@\n#undef cf_mlx_%d\n",index,name,code,index];
            if (local) [src appendString:@"#undef CFABRIC_MLX_THREAD_ARGS\n"];
            index++;
        }
        NSString *code=[NSString stringWithContentsOfFile:@"src/kernels/flash.metal"
            encoding:NSUTF8StringEncoding error:&err];
        if (!code) { NSLog(@"%@",err); return 0; }
        [src appendFormat:@"#define FLASH_METAL_ROWS %d\n%@",FLASH_METAL_ROWS,code];
        id<MTLLibrary> lib=[gpu newLibraryWithSource:src options:nil error:&err];
        if (!lib) { NSLog(@"%@",err); return 0; }
        for (unsigned type=0;type<=14;type++) {
            if (!hist[type] || (type!=GG_Q8_0 && type!=GG_Q4_K && type!=GG_Q6_K)) continue;
            for (unsigned n=1;n<=FLASH_METAL_ROWS;n++) {
                MTLFunctionConstantValues *values=[MTLFunctionConstantValues new];
                [values setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                [values setConstantValue:&n type:MTLDataTypeUInt atIndex:1];
                unsigned rows=rows_per_simd(type,n);
                [values setConstantValue:&rows type:MTLDataTypeUInt atIndex:2];
                id<MTLFunction> fn=[lib newFunctionWithName:@"packed_rows" constantValues:values error:&err];
                Pipeline p=fn ? [gpu newComputePipelineStateWithFunction:fn error:&err] : nil;
                if (p.threadExecutionWidth!=32) { NSLog(@"%@",err); return 0; }
                packed[type][n]=p;
            }
        }
        Pipeline __strong *pipes[]={&recurrentRow,&swiglu,&conv,&coefficients,&normalize,&residual,&prepare,&attend,&mergeAttention,&peak};
        NSArray *names=@[@"recurrent_row",@"swiglu",@"convolve",@"coefficients",@"normalize_delta",@"residual_norm",@"prepare_qkv",@"causal_attention",@"merge_attention",@"greedy_peak"];
        for (int i=0;i<names.count;i++) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            Pipeline p=fn ? [gpu newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (p.threadExecutionWidth!=32) { NSLog(@"%@",err); return 0; }
            *pipes[i]=p;
        }
        start=(uintptr_t)map;
        size=bytes;
        NSUInteger mask=getpagesize()-1, rounded=(bytes+mask)&~mask;
        if (!(start&mask) && rounded<=gpu.maxBufferLength)
            mapped=[gpu newBufferWithBytesNoCopy:map length:rounded
                options:MTLResourceStorageModeShared deallocator:nil];
        // The driver makes the whole mapped resource available for its
        // first command. Queue a small read while the CPU builds BPE tables.
        if (mapped && rounded<=gpu.recommendedMaxWorkingSetSize) {
            Buffer dst=[gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
            if (blit && dst) {
                [blit copyFromBuffer:mapped sourceOffset:0 toBuffer:dst destinationOffset:0 size:4];
                [blit endEncoding];
                [cmd commit];
                prefetch=cmd;
            }
        }
        views=[NSMutableDictionary dictionary];
        return 1;
    }
}

const FlashMetal *flash_metal_open_v9(const Flash *model) {
    // The checked 32-layer layouts have six FP32 tensors per recurrent
    // layer, four per attention layer and one final norm. Every other
    // tensor is a matrix with whole superblocks.
    const FlashShape *s=model->shape;
    if (s->family!=FLASH_HYBRID || s->layers!=32 || s->heads!=16 ||
        s->width>4096 || model->info.alignment<16 ||
        model->hist[GG_Q8_0]+model->hist[GG_Q4_K]+model->hist[GG_Q6_K]!=
            model->info.tensors-(24*6+8*4+1)) return NULL;
    static FlashMetal api={project,qkv,feed,recurrent,layers,workspace,release_workspace,close_model,NULL};
    const char *trace=getenv("CFLLM_METAL_TRACE");
    api.profile=trace ? profile : NULL;
    return open_packed(model->map,model->size,model->hist) ? &api : NULL;
}

#include "g4-metal.inc"
