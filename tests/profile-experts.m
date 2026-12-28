// Model-free MXFP4 down projection. Use dyadic inputs small enough that
// the scalar and SIMD reductions are exact, even in different orders.
#import "../src/kernels/gptoss-metal.h"

enum { BATCH=3, SLOTS=BATCH*GPT_TOP, REPEATS=12, TRIALS=20, MATRIX=GPT_TOP*GPT_WIDTH*GPT_ROW };
static const int widths[]={4,4,5,6,8};
enum { COUNT=sizeof(widths)/sizeof(widths[0]) };

static void fixture(NSArray<Buffer> *args,float *expected) {
    unsigned char *w=args[0].contents;
    unsigned seed=123;
    for (size_t i=0;i<MATRIX;i++) {
        seed=1664525u*seed+1013904223u;
        w[i]=i%17 ? seed>>24 : 120+(seed>>30);
    }
    // Distinct addresses model a layer sweep while keeping the same oracle.
    for (size_t offset=MATRIX;offset<args[0].length;offset+=MATRIX)
        memcpy(w+offset,w,MATRIX);
    for (Buffer b in @[args[1],args[2],args[5]]) {
        float *v=b.contents;
        for (size_t i=0;i<b.length/sizeof(float);i++) {
            seed=1664525u*seed+1013904223u;
            v[i]=((int)(seed>>28)-8)*0.125f;
        }
    }
    unsigned *ids=args[3].contents;
    float *scores=args[4].contents;
    for (int s=0;s<SLOTS;s++) {
        ids[s]=(3*s+s/GPT_TOP+2)%GPT_TOP;
        scores[s]=(float[]){.125f,.25f,.375f,.25f}[s%GPT_TOP];
    }
    float *bias=args[1].contents, *hidden=args[2].contents;
    memcpy(expected,args[5].contents,args[5].length);
    for (int s=0;s<SLOTS;s++) for (int i=0;i<GPT_WIDTH;i++) {
        int row=ids[s]*GPT_WIDTH+i;
        float d=gpt_dot(w+row*GPT_ROW,hidden+s*GPT_WIDTH);
        expected[s/GPT_TOP*GPT_WIDTH+i]+=scores[s]*(d+bias[row]);
    }
}

static int measure(NSArray<Buffer> *args,Pipeline p,int variant,int batch,int trial,const float *expected) {
    Buffer out=args[6];
    memset(out.contents,0xff,out.length);
    int rows=widths[variant];
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    bind_buffers(enc,args);
    [enc setComputePipelineState:p];
    for (size_t i=0;i<REPEATS;i++) {
        [enc setBufferOffset:i*MATRIX%args[0].length atIndex:0];
        [enc setBufferOffset:i*args[5].length atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(GPT_WIDTH/rows,batch,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
    size_t bytes=batch*GPT_WIDTH*sizeof(float);
    for (size_t i=0;i<REPEATS;i++) {
        if (!memcmp((char *)out.contents+i*args[5].length,expected,bytes)) continue;
        fprintf(stderr,"Down projection mismatch at batch %d variant %d\n",batch,variant);
        return 1;
    }
    double us=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6/REPEATS;
    if (!(us>0)) return 1;
    if (trial) printf("%d,%d,%s,%d,%.3f,%.3f\n",batch,trial,variant?"candidate":"down_mix",
        rows,us,batch*MATRIX/(us*1000));
    return 0;
}

int main(int argc,char **argv) {
    BOOL stream=argc==2 && !strcmp(argv[1],"--stream");
    if (argc!=1 && !stream) {
        fprintf(stderr,"usage: %s [--stream]\n",argv[0]);
        return 1;
    }
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        queue=[gpu newCommandQueue];
        if (!queue) { fprintf(stderr,"Metal unavailable\n"); return 1; }
        NSError *error=nil;
        NSString *src=gpt_source(&error);
        if (!src) { NSLog(@"%@",error); return 1; }
        NSString *candidate=[NSString stringWithContentsOfFile:@"tests/profile-experts.metal"
            encoding:NSUTF8StringEncoding error:&error];
        if (!candidate) { NSLog(@"%@",error); return 1; }
        Pipeline pipes[COUNT];
        for (int i=0;i<COUNT;i++) {
            MTLCompileOptions *options=[MTLCompileOptions new];
            options.preprocessorMacros=@{@"DOWN_ROWS":@(widths[i])};
            id<MTLLibrary> lib=[gpu newLibraryWithSource:i?[src stringByAppendingString:candidate]:src
                options:options error:&error];
            if (!lib) { NSLog(@"%@",error); return 1; }
            pipes[i]=pipeline(lib,i?@"down_candidate":@"down_mix");
        }
        size_t vec=GPT_WIDTH*sizeof(float);
        NSArray *args=@[alloc_buffer(stream ? REPEATS*MATRIX : MATRIX),alloc_buffer(GPT_TOP*vec),
            alloc_buffer(SLOTS*vec),alloc_buffer(SLOTS*sizeof(unsigned)),alloc_buffer(SLOTS*sizeof(float)),
            alloc_buffer(BATCH*vec),alloc_buffer(REPEATS*BATCH*vec)];
        float expected[BATCH*GPT_WIDTH];
        fixture(args,expected);
        fprintf(stderr,"%s, %d dispatches per sample, weight sets = %d\n",
            gpu.name.UTF8String,REPEATS,stream ? REPEATS : 1);
        puts("batch,trial,kernel,rows,gpu_us,logical_weight_GB_s");
        for (int batch=1;batch<=BATCH;batch++)
            for (int trial=0;trial<=TRIALS;trial++)
                for (int k=0;k<COUNT;k++) @autoreleasepool {
                    int i=(trial/2+(trial%2 ? COUNT-1-k : k))%COUNT;
                    if (measure(args,pipes[i],i,batch,trial,expected)) return 1;
                }
    }
    return 0;
}
