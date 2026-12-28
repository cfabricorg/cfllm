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

static int score(const float *q,void *storage,float *out,int groups) {
    @autoreleasepool {
        id<MTLBuffer> keys=(__bridge id<MTLBuffer>)storage;
        if (groups<=0 || groups>keys.length/(128*sizeof(float))) return 1;
        // The queue and pipeline are shared. Concurrent requests must
        // retain their own inputs and outputs through command completion.
        NSMutableDictionary *buffers=[NSThread currentThread].threadDictionary;
        id<MTLBuffer> queries=buffers[@"cfllm.qscore.queries"];
        id<MTLBuffer> scores=buffers[@"cfllm.qscore.scores"];
        if (!queries) {
            queries=[device newBufferWithLength:512*sizeof(float) options:MTLResourceStorageModeShared];
            if (!queries) return 1;
            buffers[@"cfllm.qscore.queries"]=queries;
        }
        NSUInteger bytes=groups*sizeof(float);
        if (scores.length<bytes) {
            scores=[device newBufferWithLength:keys.length/128 options:MTLResourceStorageModeShared];
            if (!scores) return 1;
            buffers[@"cfllm.qscore.scores"]=scores;
        }
        memcpy(queries.contents,q,512*sizeof(float));
        // CFabric's native Metal entry takes a table of device addresses
        // and scalar arguments in Chapel declaration order.
        uint64_t args[]={queries.gpuAddress,keys.gpuAddress,scores.gpuAddress,groups};
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if (!enc) return 1;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:queries offset:0 atIndex:1]; // unused globals
        [enc useResource:queries usage:MTLResourceUsageRead];
        [enc useResource:keys usage:MTLResourceUsageRead];
        [enc useResource:scores usage:MTLResourceUsageWrite];
        [enc dispatchThreadgroups:MTLSizeMake((groups+7)/8,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) {
            NSLog(@"Qwen4 Metal scoring failed: %@",cmd.error);
            return 1;
        }
        memcpy(out,scores.contents,bytes);
        return 0;
    }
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
