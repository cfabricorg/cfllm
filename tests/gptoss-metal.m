#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/models/gptoss.h"
#include <unistd.h>

typedef id<MTLBuffer> Buffer;
typedef id<MTLComputePipelineState> Pipeline;
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static Pipeline gate, down;

static Pipeline pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *error=nil;
    Pipeline p=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
    if (!p || p.threadExecutionWidth!=32) { NSLog(@"%@ %@",name,error); exit(1); }
    return p;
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

static int check(const GptMoe *m,int layer) {
    const size_t vec=GPT_WIDTH*sizeof(float), matrix=GPT_WIDTH*GPT_EXPERTS*GPT_ROW;
    Buffer x=alloc_buffer(vec), norm=alloc_buffer(vec), ids=alloc_buffer(16), scores=alloc_buffer(16);
    Buffer hidden=alloc_buffer(vec*4), out=alloc_buffer(vec);
    float *input=x.contents, ref[GPT_WIDTH];
    for (int i=0;i<GPT_WIDTH;i++) input[i]=sinf(i*.031f);
    gpt_route(m,input,norm.contents,ids.contents,scores.contents);
    gpt_moe(m,input,ref);
    for (int run=0;run<2;run++) @autoreleasepool {
        int repeats=run ? 100 : 1;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        weights(enc,m->gate,matrix,0);
        weights(enc,m->up,matrix,1);
        weights(enc,m->gate_bias,vec*32,2);
        weights(enc,m->up_bias,vec*32,3);
        [enc setBuffer:norm offset:0 atIndex:4];
        [enc setBuffer:ids offset:0 atIndex:5];
        [enc setBuffer:hidden offset:0 atIndex:6];
        for (int i=0;i<repeats;i++) launch(enc,gate,GPT_WIDTH*4);
        weights(enc,m->down,matrix,0);
        weights(enc,m->down_bias,vec*32,1);
        [enc setBuffer:hidden offset:0 atIndex:2];
        [enc setBuffer:ids offset:0 atIndex:3];
        [enc setBuffer:scores offset:0 atIndex:4];
        [enc setBuffer:x offset:0 atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        for (int i=0;i<repeats;i++) launch(enc,down,GPT_WIDTH);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
        float *result=out.contents;
        double err=0, energy=0;
        for (int i=0;i<GPT_WIDTH;i++) {
            double diff=result[i]-ref[i];
            err+=diff*diff;
            energy+=ref[i]*ref[i];
        }
        double rel=sqrt(err/energy);
        double us=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6/repeats;
        printf("layer %d relative L2 %.3g, %s %.1f us\n",layer,rel,run?"warm":"cold",us);
        if (!(rel<1e-4)) return 1;
    }
    return 0;
}

int main(int argc,char **argv) {
    GptWeights g;
    if (argc!=2 || gpt_open(argv[1],&g)) return 1;
    int bad=0;
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if (!gpu) { fprintf(stderr,"Metal unavailable\n"); return 1; }
        printf("%s\n",gpu.name.UTF8String);
        queue=[gpu newCommandQueue];
        NSError *error=nil;
        NSString *src=[NSString stringWithContentsOfFile:@"src/kernels/gptoss.metal"
            encoding:NSUTF8StringEncoding error:&error];
        id<MTLLibrary> lib=src ? [gpu newLibraryWithSource:src options:nil error:&error] : nil;
        if (!lib) { NSLog(@"%@",error); return 1; }
        gate=pipeline(lib,@"gate_up");
        down=pipeline(lib,@"down_mix");
        for (int l=0;l<GPT_LAYERS;l+=GPT_LAYERS-1) {
            if (check(&g.layers[l],l)) { bad=1; break; }
        }
    }
    gpt_close(&g);
    return bad;
}
