#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../models/gptoss.h"
#include <unistd.h>
#include <sys/file.h>

typedef id<MTLBuffer> Buffer;
typedef id<MTLComputePipelineState> Pipeline;
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static Pipeline gate, down, rms, route;

// Two copies of the weights can wire over 24 GiB. Coordinate cooperating
// test processes even when they run in different build directories.
// Normal servers share the lock. Only benchmarks require exclusive access.
static int metal_session(void) {
    static int held=-1;
    if (held>=0) return 0;
#ifdef CFLLM_METAL_TEST
    BOOL exclusive=YES;
#else
    BOOL exclusive=getenv("CFLLM_METAL_BENCH")!=NULL;
#endif
    NSString *path=[NSTemporaryDirectory() stringByAppendingPathComponent:@"cfllm-metal.lock"];
    int fd=open(path.fileSystemRepresentation,O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600);
    if (fd<0 || flock(fd,(exclusive ? LOCK_EX : LOCK_SH)|LOCK_NB)) {
        perror("Cannot reserve Metal for CFLLM");
        if (fd>=0) close(fd);
        if (exclusive) fprintf(stderr,"Run Metal benchmarks with no other CFLLM Metal sessions\n");
        return exclusive;
    }
    held=fd; // The OS releases the reservation on process exit.
    return 0;
}

// Each SIMD group projects four rows of one selected expert. The down
// pass groups four SIMD groups together to mix the selected experts.
enum { GPT_EXPERT_TILES = GPT_WIDTH / 4 * GPT_TOP };

static NSString *gpt_source(NSError **error) {
    NSString *linear=[NSString stringWithContentsOfFile:@"build/gpt-linear.metal"
        encoding:NSUTF8StringEncoding error:error];
    if (!linear) return nil;
    NSString *head=[NSString stringWithContentsOfFile:@"build/gpt-head.metal"
        encoding:NSUTF8StringEncoding error:error];
    if (!head) return nil;
    NSString *vocab=[NSString stringWithContentsOfFile:@"build/gpt-vocab.metal"
        encoding:NSUTF8StringEncoding error:error];
    if (!vocab) return nil;
    NSString *batch=[NSString stringWithContentsOfFile:@"build/gpt-batch.metal"
        encoding:NSUTF8StringEncoding error:error];
    if (!batch) return nil;
    NSString *src=[NSString stringWithContentsOfFile:@"src/kernels/gptoss.metal"
        encoding:NSUTF8StringEncoding error:error];
    if (!src) return nil;
    return [NSString stringWithFormat:@"#define CFABRIC_MLX 1\n%@\n"
        @"#define cf_mlx_0 cf_head\n%@\n#undef cf_mlx_0\n"
        @"#define cf_mlx_0 cf_vocab\n%@\n#undef cf_mlx_0\n"
        @"#define cf_mlx_0 cf_batch\n%@\n#undef cf_mlx_0\n%@",linear,head,vocab,batch,src];
}

static id<MTLLibrary> gpt_library(NSError **error) {
    NSString *source=gpt_source(error);
    return source ? [gpu newLibraryWithSource:source options:nil error:error] : nil;
}

// Specialize the Chapel matrix helper once for each live batch width.
// A zero width selects an ordinary kernel without function constants.
static Pipeline make_pipeline(id<MTLLibrary> lib, NSString *name, unsigned batch) {
    NSError *error=nil;
    id<MTLFunction> fn;
    if (batch) {
        MTLFunctionConstantValues *values=[MTLFunctionConstantValues new];
        [values setConstantValue:&batch type:MTLDataTypeUInt atIndex:0];
        fn=[lib newFunctionWithName:name constantValues:values error:&error];
    } else fn=[lib newFunctionWithName:name];
    Pipeline p=fn ? [gpu newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!p || p.threadExecutionWidth!=32) { NSLog(@"%@ %@",name,error); exit(1); }
    return p;
}

static Pipeline pipeline(id<MTLLibrary> lib, NSString *name) {
    return make_pipeline(lib,name,0);
}

static Pipeline attention, attention2, attention8;

static void prepare_attention(id<MTLLibrary> lib) {
    attention=pipeline(lib,@"attention");
    attention2=pipeline(lib,@"attention2");
    attention8=pipeline(lib,@"attention8");
}

// Keep more groups in flight for short contexts. The grid's Y axis
// batches causal queries with the same number of 128-position chunks.
static void dispatch_attention(id<MTLComputeCommandEncoder> enc,unsigned chunks,unsigned rows) {
    unsigned heads=chunks==1 ? 1 : chunks<=4 ? 2 : 8;
    Pipeline p=heads==1 ? attention : heads==2 ? attention2 : attention8;
    [enc setComputePipelineState:p];
    [enc dispatchThreadgroups:MTLSizeMake(64*chunks/heads,rows,1)
        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static Buffer alloc_buffer(size_t size) {
    Buffer b=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!b) exit(1);
    return b;
}

// Bind a page-aligned window of the existing read-only GGUF mapping.
static void weights(id<MTLComputeCommandEncoder> enc, const void *ptr, size_t bytes, int index) {
    size_t mask=getpagesize()-1, offset=(uintptr_t)ptr&mask;
    void *base=(void *)((uintptr_t)ptr-offset);
    Buffer b=[gpu newBufferWithBytesNoCopy:base length:(offset+bytes+mask)&~mask
        options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) exit(1);
    [enc setBuffer:b offset:offset atIndex:index];
}

static void launch(id<MTLComputeCommandEncoder> enc, Pipeline p, int rows) {
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(rows*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}


static void bind_buffers(id<MTLComputeCommandEncoder> enc, NSArray *args) {
    for (NSUInteger i=0;i<args.count;i++) [enc setBuffer:args[i] offset:0 atIndex:i];
}

static void dispatch(id<MTLComputeCommandEncoder> enc, Pipeline p, int threads) {
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}
