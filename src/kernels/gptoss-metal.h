#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../models/gptoss.h"
#include <errno.h>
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
        BOOL busy=fd>=0 && errno==EWOULDBLOCK;
        perror("Cannot reserve Metal for CFLLM");
        if (fd>=0) close(fd);
        if (exclusive) fprintf(stderr,"Run Metal benchmarks with no other CFLLM Metal sessions\n");
        else if (busy) fprintf(stderr,"A CFLLM Metal benchmark is running\n");
        return exclusive || busy;
    }
    held=fd; // The OS releases the reservation on process exit.
    return 0;
}

// Each SIMD group projects four rows of one selected expert. The down
// pass groups four SIMD groups together to mix the selected experts.
enum { GPT_EXPERT_TILES = GPT_WIDTH / 4 * GPT_TOP };

static BOOL packedExperts;

// A tile of four GGUF rows contains 90 blocks per row. Each block
// becomes four 16-byte loads, one per lane, and a shared four-byte scale
// vector. Permute the middle bytes so the two half pairs decode in order.
static void pack_experts(unsigned char *dst,const unsigned char *src,int rows) {
    enum { blocks=GPT_WIDTH/32 };
    _Static_assert(GPT_ROW==17*blocks && GPT_WIDTH%4==0,"MXFP4 tile layout");
    for (int i=0;i<rows;i+=4,src+=4*GPT_ROW,dst+=4*GPT_ROW) {
        unsigned char *scales=dst+64*blocks;
        for (int b=0;b<blocks;b++) {
            for (int r=0;r<4;r++) {
                const unsigned char *block=src+r*GPT_ROW+b*17;
                scales[b*4+r]=block[0];
                for (int j=0;j<4;j++) {
                    const unsigned char *x=block+1+4*j;
                    unsigned char *word=dst+64*b+16*j+4*r;
                    word[0]=x[0]; word[1]=x[2]; word[2]=x[1]; word[3]=x[3];
                }
            }
        }
    }
}

static NSString *gpt_source(NSError **error) {
    NSMutableString *source=[NSMutableString stringWithString:@"#define CFABRIC_MLX 1\n"];
    if (packedExperts) [source appendString:@"#define CFLLM_PACKED_EXPERTS 1\n"];
    for (NSString *name in @[@"linear",@"head",@"vocab",@"batch",@"bias",@"residual"]) {
        NSString *path=[NSString stringWithFormat:@"build/gpt-%@.metal",name];
        NSString *helper=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:error];
        if (!helper) return nil;
        if (![name isEqual:@"linear"]) [source appendFormat:@"#define cf_mlx_0 cf_%@\n",name];
        [source appendFormat:@"%@\n#undef cf_mlx_0\n",helper];
    }
    NSString *src=[NSString stringWithContentsOfFile:@"src/kernels/gptoss.metal"
        encoding:NSUTF8StringEncoding error:error];
    return src ? [source stringByAppendingString:src] : nil;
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
