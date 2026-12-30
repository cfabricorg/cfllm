#import <Metal/Metal.h>
#include "qscore-metal.h"

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;

static float *resize_keys(void **storage,int groups) {
    @autoreleasepool {
        id<MTLBuffer> old=(__bridge id<MTLBuffer>)*storage;
        id<MTLBuffer> next=nil;
        if (groups) {
            NSUInteger bytes=(NSUInteger)groups*128*sizeof(float);
            next=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!next) return NULL;
            if (old) memcpy(next.contents,old.contents,MIN(bytes,old.length));
        }
        if (*storage) CFRelease(*storage);
        *storage=(__bridge_retained void *)next;
        return next.contents;
    }
}

int qscore_metal_tile(const float *q,void *storage,float *out,int stride,const int *limits,int n) {
    @autoreleasepool {
        id<MTLBuffer> keys=(__bridge id<MTLBuffer>)storage;
        if (n<=0 || stride<=0 || stride>keys.length/(128*sizeof(float))) return 1;
        for (int r=0;r<n;r++) if (limits[r]<=0 || limits[r]>stride) return 1;
        // The queue and pipeline are shared. Concurrent requests must
        // retain their own inputs and outputs through command completion.
        NSMutableDictionary *buffers=[NSThread currentThread].threadDictionary;
        id<MTLBuffer> queries=buffers[@"cfllm.qscore.queries"];
        id<MTLBuffer> scores=buffers[@"cfllm.qscore.scores"];
        NSUInteger input=(NSUInteger)n*512*sizeof(float);
        if (queries.length<input) {
            queries=[device newBufferWithLength:input options:MTLResourceStorageModeShared];
            if (!queries) return 1;
            buffers[@"cfllm.qscore.queries"]=queries;
        }
        NSUInteger bytes=(NSUInteger)n*stride*sizeof(float);
        if (scores.length<bytes) {
            scores=[device newBufferWithLength:MAX(bytes,keys.length/128) options:MTLResourceStorageModeShared];
            if (!scores) return 1;
            buffers[@"cfllm.qscore.scores"]=scores;
        }
        memcpy(queries.contents,q,input);
        // CFabric's native Metal entry takes a table of device addresses
        // and scalar arguments in Chapel declaration order.
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return 1;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:queries offset:0 atIndex:1]; // unused globals
        [enc useResource:queries usage:MTLResourceUsageRead];
        [enc useResource:keys usage:MTLResourceUsageRead];
        [enc useResource:scores usage:MTLResourceUsageWrite];
        // Independent queries share the same pooled keys. Only expose
        // completed groups to each invocation of the Chapel kernel.
        for (int r=0;r<n;r++) {
            uint64_t args[]={queries.gpuAddress+r*512ull*sizeof(float),keys.gpuAddress,
                scores.gpuAddress+(NSUInteger)r*stride*sizeof(float),limits[r]};
            [enc setBytes:args length:sizeof(args) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((limits[r]+7)/8,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) {
            NSLog(@"Qwen4 Metal scoring failed: %@",cmd.error);
            return 1;
        }
        for (int r=0;r<n;r++) {
            NSUInteger offset=(NSUInteger)r*stride;
            memcpy(out+offset,(float *)scores.contents+offset,limits[r]*sizeof(float));
        }
        return 0;
    }
}

static int score(const float *q,void *storage,float *out,int groups) {
    return qscore_metal_tile(q,storage,out,groups,&groups,1);
}

const QMetal *qscore_metal_init(void) {
    static const QMetal api={resize_keys,score};
    @autoreleasepool {
        device=MTLCreateSystemDefaultDevice();
        queue=[device newCommandQueue];
        if (!queue) return NULL;
        NSError *error=nil;
        NSString *source=[NSString stringWithContentsOfFile:@"build/qscore.metal"
            encoding:NSUTF8StringEncoding error:&error];
        id<MTLLibrary> lib=source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
        if (lib.functionNames.count!=1) {
            NSLog(@"Cannot load Chapel scoring kernel: %@",error);
            return NULL;
        }
        id<MTLFunction> fn=[lib newFunctionWithName:lib.functionNames.firstObject];
        pipeline=[device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline || pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<256) {
            NSLog(@"Unsupported Qwen4 Metal pipeline: %@",error);
            return NULL;
        }
        return &api;
    }
}
