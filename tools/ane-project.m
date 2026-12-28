// Stream independent fixed-width FP32 vectors through a compiled Core ML
// neural network. Keep the foreground Metal decoder out of this process.
#import <CoreML/CoreML.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

static BOOL plannedForANE(NSURL *url,MLModelConfiguration *config) {
    dispatch_semaphore_t done=dispatch_semaphore_create(0);
    __block BOOL supported=NO;
    [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan *plan,NSError *error) {
        if (!plan) NSLog(@"%@",error);
        NSArray *layers=plan.modelStructure.neuralNetwork.layers;
        supported=layers.count>0;
        for (MLModelStructureNeuralNetworkLayer *layer in layers) {
            MLComputePlanDeviceUsage *usage=[plan computeDeviceUsageForNeuralNetworkLayer:layer];
            if (![usage.preferredComputeDevice isKindOfClass:MLNeuralEngineComputeDevice.class]) {
                supported=NO;
                break;
            }
        }
        dispatch_semaphore_signal(done);
    }];
    return dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,30*NSEC_PER_SEC))==0 && supported;
}

static MLMultiArray *vector(MLFeatureDescription *feature) {
    MLMultiArrayConstraint *c=feature.multiArrayConstraint;
    if (c.dataType!=MLMultiArrayDataTypeFloat32 || c.shape.count!=1 ||
        c.shapeConstraint.type!=MLMultiArrayShapeConstraintTypeEnumerated ||
        c.shapeConstraint.enumeratedShapes.count!=1 ||
        c.shape[0].longLongValue<1 || c.shape[0].longLongValue>INT_MAX/sizeof(float)) return nil;
    return [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:nil];
}

static BOOL valid(MLMultiArray *a) {
    if (!a || a.dataType!=MLMultiArrayDataTypeFloat32 || a.strides.count!=1 ||
        a.strides[0].intValue!=1) return NO;
    const float *values=a.dataPointer;
    for (NSInteger i=0;i<a.count;i++) if (!isfinite(values[i])) return NO;
    return YES;
}

static int project(NSURL *url,long gap) {
    MLModelConfiguration *config=[MLModelConfiguration new];
    config.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    if (!plannedForANE(url,config)) {
        fprintf(stderr,"Need a compiled neural network with all layers planned for ANE\n");
        return 1;
    }
    NSError *error=nil;
    MLModel *model=[MLModel modelWithContentsOfURL:url configuration:config error:&error];
    if (!model) { NSLog(@"%@",error); return 1; }
    NSDictionary *inputs=model.modelDescription.inputDescriptionsByName;
    NSDictionary *outputs=model.modelDescription.outputDescriptionsByName;
    NSString *input=inputs.allKeys.firstObject, *output=outputs.allKeys.firstObject;
    MLMultiArray *x=inputs.count==1 ? vector(inputs[input]) : nil;
    MLMultiArray *y=outputs.count==1 ? vector(outputs[output]) : nil;
    if (!x || !y || x.strides[0].intValue!=1) {
        fprintf(stderr,"Need one fixed FP32 input vector and one fixed FP32 output vector\n");
        return 1;
    }
    MLDictionaryFeatureProvider *in=[[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{input:x} error:&error];
    if (!in) { NSLog(@"%@",error); return 1; }
    MLPredictionOptions *options=[MLPredictionOptions new];
    options.outputBackings=@{output:y};
    size_t bytes=x.count*sizeof(float);
    fprintf(stderr,"ANE plan: %ld -> %ld floats, %ld us gap\n",(long)x.count,(long)y.count,gap);
    for (;;) @autoreleasepool {
        size_t n=fread(x.dataPointer,1,bytes,stdin);
        if (!n && feof(stdin) && !ferror(stdin)) return 0;
        if (n!=bytes || !valid(x)) {
            fprintf(stderr,"Incomplete or non-finite input vector\n");
            return 1;
        }
        NSError *err=nil;
        id<MLFeatureProvider> result=[model predictionFromFeatures:in options:options error:&err];
        if (!result) { NSLog(@"%@",err); return 1; }
        MLMultiArray *row=[result featureValueForName:output].multiArrayValue;
        if (!valid(row) || row.count!=y.count) {
            fprintf(stderr,"Invalid or non-finite output vector\n");
            return 1;
        }
        if (fwrite(row.dataPointer,sizeof(float),row.count,stdout)!=row.count || fflush(stdout)) return 1;
        if (gap) {
            struct timespec delay={gap/1000000,(gap%1000000)*1000};
            while (nanosleep(&delay,&delay) && errno==EINTR) {}
        }
    }
}

int main(int argc,char **argv) {
    @autoreleasepool {
        long gap=0;
        if (argc==3) {
            char *end;
            gap=strtol(argv[2],&end,10);
            if (end==argv[2] || *end || gap<0 || gap>1000000) return 1;
        } else if (argc!=2) {
            fprintf(stderr,"Usage: %s file.mlmodelc [gap_us] <input.f32 >output.f32\n",argv[0]);
            return 1;
        }
        pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND,0);
        return project([NSURL fileURLWithPath:@(argv[1])],gap);
    }
}
