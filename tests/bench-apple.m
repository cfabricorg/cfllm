#import <CoreML/CoreML.h>
#import "../src/kernels/gptoss-metal.h"
#include <math.h>
#include <time.h>

// The same small binary fractions fit BF16 and FP16 exactly.
// The scalar reference uses only products of integers scaled by 2^-13.

enum { rows=4096, cols=2880, samples=31 };
extern void gpt_linear(const float *, const uint16_t *, const float *,
                       const float *, float *, int, int);
static float ref[rows];

static int compare(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}

static double measure(const char *name,int batch,const float *(^run)(void)) {
    double times[samples],worst=0;
    for (int i=-4;i<samples;i++) @autoreleasepool {
        uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const float *out=run();
        uint64_t end=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (!out) exit(1);
        if (i>=0) times[i]=(end-start)*.001/batch;
        for (int j=0;j<rows;j++) {
            if (!isfinite(out[j])) exit(1);
            worst=fmax(worst,fabs(out[j]-ref[j]));
        }
    }
    qsort(times,samples,sizeof(double),compare);
    printf("%-22s median %7.1f us [%6.1f, %6.1f], max error %.8g\n",name,times[samples/2],times[0],times[samples-1],worst);
    return worst;
}

static void coreml(NSURL *url,MLComputeUnits units,const char *name,MLDictionaryFeatureProvider *in) {
    MLModelConfiguration *config=[MLModelConfiguration new];
    config.computeUnits=units;
    dispatch_semaphore_t done=dispatch_semaphore_create(0);
    [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan *plan,NSError *error) {
        if (!plan) NSLog(@"%@",error);
        for (MLModelStructureNeuralNetworkLayer *layer in plan.modelStructure.neuralNetwork.layers) {
            MLComputePlanDeviceUsage *usage=[plan computeDeviceUsageForNeuralNetworkLayer:layer];
            const char *device=usage ? NSStringFromClass([usage.preferredComputeDevice class]).UTF8String : "unknown";
            printf("%s planned device: %s\n",name,device);
        }
        dispatch_semaphore_signal(done);
    }];
    if (dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,30*NSEC_PER_SEC))) exit(1);
    NSError *error=nil;
    MLModel *model=[MLModel modelWithContentsOfURL:url configuration:config error:&error];
    if (!model) { NSLog(@"%@",error); exit(1); }
    // Keep the output alive while the harness checks its data pointer.
    __block MLMultiArray *result;
    measure(name,1,^const float *{
        NSError *err=nil;
        id<MLFeatureProvider> y=[model predictionFromFeatures:in error:&err];
        result=[y featureValueForName:@"y"].multiArrayValue;
        if (!result || result.count!=rows || result.dataType!=MLMultiArrayDataTypeFloat32 ||
            result.strides.lastObject.intValue!=1) { NSLog(@"%@",err); exit(1); }
        return result.dataPointer;
    });
}

int main(int argc,char **argv) {
    @autoreleasepool {
        if (argc!=2) return 1;
        for (id device in MLAllComputeDevices()) NSLog(@"%@",device);
        gpu=MTLCreateSystemDefaultDevice();
        queue=[gpu newCommandQueue];
        if (!queue) return 1;
        NSError *error=nil;
        id<MTLLibrary> lib=gpt_library(&error);
        if (!lib) { NSLog(@"%@",error); return 1; }
        Pipeline linear=pipeline(lib,@"linear");
        __attribute__((objc_precise_lifetime)) Buffer input=alloc_buffer(cols*4), weight=alloc_buffer(rows*cols*2);
        Buffer output=alloc_buffer(rows*4), zeros=alloc_buffer(rows*4);
        float *x=input.contents, *y=output.contents, *zero=zeros.contents;
        uint16_t *w=weight.contents;
        for (int i=0;i<cols;i++) x[i]=(i%13-6)*.125f;
        for (unsigned j=0;j<rows*cols;j++) {
            int v=(int)((j*2654435761u)>>25)-64;
            float f=v/1024.f;
            uint32_t bits;
            memcpy(&bits,&f,4);
            w[j]=bits>>16;
            ref[j/cols]+=f*x[j%cols];
        }
        if (measure("Chapel ARM64",1,^const float *{
            gpt_linear(x,w,zero,zero,y,rows,cols);
            return y;
        })!=0) return 1;
        for (int batch=1;batch<=32;batch*=32) {
            for (int j=0;j<rows;j++) y[j]=NAN;
            if (measure(batch==1?"Chapel Metal single":"Chapel Metal x32",batch,^const float *{
                id<MTLCommandBuffer> cmd=[queue commandBuffer];
                id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
                bind_buffers(enc,@[weight,input,output,zeros,zeros]);
                unsigned width=cols;
                [enc setBytes:&width length:4 atIndex:5];
                for (int i=0;i<batch;i++) launch(enc,linear,rows/4);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (!cmd || cmd.error) { NSLog(@"%@",cmd.error); exit(1); }
                return y;
            })!=0) return 1;
        }
        NSURL *url=[NSURL fileURLWithPath:@(argv[1])];
        MLMultiArray *a=[[MLMultiArray alloc] initWithDataPointer:x shape:@[@(cols)]
            dataType:MLMultiArrayDataTypeFloat32 strides:@[@1] deallocator:nil error:&error];
        if (!a) { NSLog(@"%@",error); return 1; }
        MLDictionaryFeatureProvider *in=[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x":a} error:&error];
        if (!in) { NSLog(@"%@",error); return 1; }
        coreml(url,MLComputeUnitsCPUOnly,"Core ML CPU",in);
        coreml(url,MLComputeUnitsCPUAndGPU,"Core ML CPU+GPU",in);
        coreml(url,MLComputeUnitsCPUAndNeuralEngine,"Core ML CPU+ANE",in);
    }
}
