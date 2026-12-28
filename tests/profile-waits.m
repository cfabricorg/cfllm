// Trace the actual forward() dispatches without changing the server. Apple
// stage counters need separate passes, so time a normal command as well.
#import "../src/models/gptoss-metal.m"

enum { MAX_CALLS=512, RUNS=5 };
static double now(void) { return NSProcessInfo.processInfo.systemUptime; }

static NSString *kernel_name(Pipeline p) {
#define NAME(fn) if (p==fn) return @#fn
    if (p==gateBatch) return @"gate";
    NAME(rms); NAME(qkv); NAME(qkvBias); NAME(rope); NAME(attention);
    NAME(attention2); NAME(attention8); NAME(windowAttention); NAME(merge);
    NAME(linear); NAME(outBias); NAME(route); NAME(gate); NAME(down);
    if (p==downBatch || p==downReduce) return @"down";
    NAME(vocab); NAME(winners);
#undef NAME
    for (int b=2;b<=PREFILL;b++) {
        if (p==qkvBatch[b]) return @"qkvBatch";
        if (p==outBatch[b]) return @"outBatch";
        if (b<=TILE && p==vocabBatch[b]) return @"vocabBatch";
    }
    abort();
}

// Only implement selectors used by forward. Replay bindings across passes,
// including the query that stays bound from RoPE to attention.
@interface Trace : NSObject {
    id<MTLCommandQueue> real;
    id<MTLCommandBuffer> cmd;
    id<MTLCounterSampleBuffer> samples;
    Buffer buffers[16];
    NSUInteger offsets[16];
    NSData *bytes[16];
    Pipeline kernel;
    NSString *names[MAX_CALLS];
    unsigned calls;
@public
    BOOL split;
    double start, commit, wait, end, gpuTime;
}
- (BOOL)prepare;
- (BOOL)report:(const char *)mode trial:(int)trial;
@end

@implementation Trace
- (BOOL)prepare {
    real=queue;
    if (![gpu supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return NO;
    MTLCounterSampleBufferDescriptor *d=[MTLCounterSampleBufferDescriptor new];
    for (id<MTLCounterSet> set in gpu.counterSets)
        if ([set.name isEqual:MTLCommonCounterSetTimestamp]) d.counterSet=set;
    if (!d.counterSet) return NO;
    d.storageMode=MTLStorageModeShared;
    d.sampleCount=2*MAX_CALLS;
    NSError *error=nil;
    samples=[gpu newCounterSampleBufferWithDescriptor:d error:&error];
    if (!samples) NSLog(@"%@",error);
    return samples!=nil;
}
- (id)commandBuffer {
    calls=0;
    cmd=[real commandBuffer];
    return self;
}
- (id)computeCommandEncoder {
    if (!split) return [cmd computeCommandEncoder];
    for (int i=0;i<16;i++) { buffers[i]=nil; bytes[i]=nil; }
    return self;
}
- (void)setBuffer:(Buffer)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    buffers[i]=b; offsets[i]=o; bytes[i]=nil;
}
- (void)setBuffers:(const Buffer [])b offsets:(const NSUInteger *)o withRange:(NSRange)r {
    for (NSUInteger j=0;j<r.length;j++) [self setBuffer:b[j] offset:o[j] atIndex:r.location+j];
}
- (void)setBytes:(const void *)ptr length:(NSUInteger)n atIndex:(NSUInteger)i {
    buffers[i]=nil; bytes[i]=[NSData dataWithBytes:ptr length:n];
}
- (void)setComputePipelineState:(Pipeline)p { kernel=p; }
- (id<MTLComputeCommandEncoder>)pass {
    if (calls>=MAX_CALLS) abort();
    MTLComputePassDescriptor *d=[MTLComputePassDescriptor computePassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer=samples;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex=2*calls;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex=2*calls+1;
    names[calls++]=kernel_name(kernel);
    id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoderWithDescriptor:d];
    [e setComputePipelineState:kernel];
    for (int i=0;i<16;i++) {
        if (buffers[i]) [e setBuffer:buffers[i] offset:offsets[i] atIndex:i];
        if (bytes[i]) [e setBytes:bytes[i].bytes length:bytes[i].length atIndex:i];
    }
    return e;
}
- (void)dispatchThreads:(MTLSize)n threadsPerThreadgroup:(MTLSize)w {
    id<MTLComputeCommandEncoder> e=[self pass];
    [e dispatchThreads:n threadsPerThreadgroup:w];
    [e endEncoding];
}
- (void)dispatchThreadgroups:(MTLSize)n threadsPerThreadgroup:(MTLSize)w {
    id<MTLComputeCommandEncoder> e=[self pass];
    [e dispatchThreadgroups:n threadsPerThreadgroup:w];
    [e endEncoding];
}
- (void)endEncoding {}
- (void)commit { commit=now(); [cmd commit]; wait=now(); }
- (void)waitUntilCompleted {
    [cmd waitUntilCompleted];
    end=now();
    gpuTime=cmd.GPUEndTime-cmd.GPUStartTime;
}
- (NSError *)error { return cmd.error; }
- (BOOL)report:(const char *)mode trial:(int)trial {
    NSData *data=[samples resolveCounterRange:NSMakeRange(0,2*calls)];
    const MTLCounterResultTimestamp *t=data.bytes;
    if (!calls || data.length!=2*calls*sizeof(*t)) return NO;
    NSMutableDictionary *totals=[NSMutableDictionary dictionary], *counts=[NSMutableDictionary dictionary];
    for (unsigned i=0;i<calls;i++) {
        uint64_t a=t[2*i].timestamp, b=t[2*i+1].timestamp;
        if (b<=a || b==MTLCounterErrorValue) return NO;
        NSString *k=names[i];
        totals[k]=@([totals[k] doubleValue]+(b-a)/1000.);
        counts[k]=@([counts[k] intValue]+1);
    }
    for (NSString *k in [totals.allKeys sortedArrayUsingSelector:@selector(compare:)])
        printf("%s,%d,stage,%s,%d,%.3f\n",mode,trial,k.UTF8String,[counts[k] intValue],[totals[k] doubleValue]);
    return YES;
}
@end

static int profile(Trace *trace,const char *mode,int pos,int batch,int predict,const int *tokens,int r) {
    int out[TILE];
    @autoreleasepool {
        trace->split=NO;
        trace->start=now();
        if (forward(tokens,pos,batch,predict,out)) return 1;
        double finish=now();
        double times[]={trace->commit-trace->start,trace->wait-trace->commit,
            trace->end-trace->wait,finish-trace->end,trace->gpuTime,finish-trace->start};
        const char *labels[]={"prepare_encode","commit","host_wait","readback","gpu","wall"};
        for (int i=0;i<6;i++) printf("%s,%d,normal,%s,1,%.3f\n",mode,r,labels[i],times[i]*1e6);
        NSData *stateRef=[NSData dataWithBytes:state.contents length:batch*2880*4];
        NSData *logitRef=[NSData dataWithBytes:logits.contents length:predict*VOCAB*4];
        trace->split=YES;
        if (forward(tokens,pos,batch,predict,out) ||
            memcmp(state.contents,stateRef.bytes,stateRef.length) ||
            (predict && memcmp(logits.contents,logitRef.bytes,logitRef.length))) {
            fprintf(stderr,"Instrumented output mismatch for %s\n",mode);
            return 1;
        }
        printf("%s,%d,split,gpu,1,%.3f\n",mode,r,trace->gpuTime*1e6);
        if (![trace report:mode trial:r]) { fprintf(stderr,"Invalid Metal timestamps\n"); return 1; }
        trace->split=NO;
        fflush(stdout);
    }
    return 0;
}

static NSString *lookup(int count) {
    NSMutableString *text=[NSMutableString stringWithString:
        @"Find the deployment region for service 23. Return just the region name."];
    NSArray *regions=@[@"east",@"west",@"north",@"south"];
    for (int i=0;i<count;i++) [text appendFormat:@"\nService %d: region %@.",i,regions[i%4]];
    return text;
}

// Compare the previous 8/4/remainder schedule with one live prompt
// batch. Keep the same prefix, final vocabulary projection and routing.
static int compare_tails(void) {
    NSMutableArray *tokens=[NSMutableArray array];
    if (vocabulary() || encode(lookup(40),tokens) || tokens.count<128+PREFILL) return 1;
    int input[128+PREFILL], next;
    for (int i=0;i<128+PREFILL;i++) input[i]=[tokens[i] intValue];
    for (int i=0;i<128;i+=PREFILL)
        if (forward(input+i,i,PREFILL,0,NULL)) return 1;
    puts("trial,rows,passes,seconds");
    for (int r=0;r<RUNS;r++) for (int n=TILE+1;n<PREFILL;n++) @autoreleasepool {
        if (n==8) continue;
        NSData *reference=nil;
        for (int k=0;k<2;k++) {
            BOOL together=(r+k)%2;
            int passes=0;
            double start=now();
            for (int i=0;i<n;passes++) {
                int left=n-i, rows=together ? left : left>=8 ? 8 : MIN(TILE,left);
                if (forward(input+128+i,128+i,rows,rows==left,&next)) return 1;
                i+=rows;
            }
            double elapsed=now()-start;
            if (!reference) reference=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
            if (memcmp(reference.bytes,logits.contents,reference.length)) {
                fprintf(stderr,"Tail logits changed at width %d in trial %d\n",n,r);
                return 1;
            }
            printf("%d,%d,%d,%.6f\n",r,n,passes,elapsed);
        }
        fflush(stdout);
    }
    return 0;
}

// Compare entire prompt passes, including routing and the final full head.
// Run the original kernel over exactly the same batch, not serial prefill.
typedef enum { WIDTHS, GATE, DOWN, GRIDS, BIAS, TAILS } Comparison;
static int compare_prefill(Comparison mode) {
    NSMutableArray *tokens=[NSMutableArray arrayWithObject:@200006];
    if (vocabulary() || encode(@"system",tokens)) return 1;
    [tokens addObject:@200008];
    if (encode(@"Reasoning: low",tokens)) return 1;
    [tokens addObjectsFromArray:@[@200007,@200006]];
    if (encode(@"user",tokens)) return 1;
    [tokens addObject:@200008];
    if (encode(lookup(40),tokens)) return 1;
    [tokens addObjectsFromArray:@[@200007,@200006]];
    if (encode(@"assistant",tokens)) return 1;
    Pipeline paired=gateBatch, pairedDown=downBatch;
    Pipeline qs[2][PREFILL+1], outs[2][PREFILL+1], qb=nil, ob=nil;
    if (mode==BIAS) {
        NSError *error=nil;
        NSString *source=gpt_source(&error);
        if (!source) return 1;
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.preprocessorMacros=@{@"CFLLM_SPLIT_BIAS":@1};
        id<MTLLibrary> lib=[gpu newLibraryWithSource:source options:options error:&error];
        if (!lib) { NSLog(@"%@",error); return 1; }
        qb=pipeline(lib,@"qkv_bias");
        ob=pipeline(lib,@"out_bias");
        for (int b=2;b<=PREFILL;b++) if (qkvBatch[b]) {
            qs[0][b]=make_pipeline(lib,@"qkv_batch",b);
            outs[0][b]=make_pipeline(lib,@"out_batch",b);
            qs[1][b]=qkvBatch[b];
            outs[1][b]=outBatch[b];
        }
    }
    NSData *reference=nil;
    int choices=mode==WIDTHS ? 3 : 2;
    const char *label=mode==WIDTHS ? "width" : mode==GRIDS ? "blocks" : mode==BIAS ? "fused" : "paired";
    printf("trial,%s,tokens,seconds\n",label);
    for (int r=0;r<RUNS;r++) for (int k=0;k<choices;k++) @autoreleasepool {
        int choice=(r+k)%choices, cached;
        promptWidth=mode==WIDTHS ? TILE<<choice : PREFILL;
        gateBatch=mode==GATE && !choice ? gate : paired;
        downBatch=mode==DOWN && !choice ? nil : pairedDown;
        if (mode==BIAS) {
            qkvBias=choice ? nil : qb;
            outBias=choice ? nil : ob;
            for (int b=2;b<=PREFILL;b++) if (qkvBatch[b]) {
                qkvBatch[b]=qs[choice][b];
                outBatch[b]=outs[choice][b];
            }
        }
        projectionLimit=mode==GRIDS && !choice ? 1 : PREFILL/4;
        active->prompt=nil;
        double start=now();
        if (prefill(tokens,0,&cached)<0 || cached) return 1;
        double elapsed=now()-start;
        if (!reference) reference=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
        if (memcmp(reference.bytes,logits.contents,reference.length)) {
            fprintf(stderr,"Prefill logits changed in trial %d\n",r);
            return 1;
        }
        int value=mode==WIDTHS ? promptWidth : mode==GRIDS ? projectionLimit : choice;
        printf("%d,%d,%lu,%.6f\n",r,value,(unsigned long)tokens.count,elapsed);
        fflush(stdout);
    }
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        Comparison mode=GATE;
        if (argc==3) {
            if (!strcmp(argv[2],"--compare-widths")) mode=WIDTHS;
            else if (!strcmp(argv[2],"--compare-tails")) mode=TAILS;
            else if (!strcmp(argv[2],"--compare-down")) mode=DOWN;
            else if (!strcmp(argv[2],"--compare-bias")) mode=BIAS;
            else if (!strcmp(argv[2],"--compare-grids")) mode=GRIDS;
            else if (strcmp(argv[2],"--compare-experts")) return 1;
        } else if (argc!=2) return 1;
        // Match the server's attention scratch capacity. A tiny context
        // splits wide tiles into many extra RoPE, attention and merge passes.
        context=131072;
        if (setup(argv[1])) return 1;
        if (mode==TAILS) return compare_tails();
        if (argc==3) return compare_prefill(mode);
        Trace *trace=[Trace new];
        if (![trace prepare]) { fprintf(stderr,"Metal stage timestamps unavailable\n"); return 1; }
        fprintf(stderr,"%s, full vocabulary, up to %d prefill rows\n",gpu.name.UTF8String,PREFILL);
        if (gpt_metal_warmup()) return 1;
        queue=(id)trace;
        puts("mode,trial,scope,name,calls,total_us");
        // A structured lookup with varied IDs exercises real expert routing.
        NSMutableArray *ids=[NSMutableArray array];
        if (vocabulary() || encode(lookup(80),ids) || ids.count<520) return 1;
        int tokens[520];
        for (int i=0;i<520;i++) tokens[i]=[ids[i] intValue];
        for (int pos=0;pos<=516;pos+=4) {
            if (pos==64 || pos==516) {
                for (int r=0;r<RUNS;r++)
                    if (profile(trace,pos==64 ? "short" : "longer",pos,1,1,tokens+pos,r)) return 1;
            }
            if (pos==256) {
                const char *names[]={"prefill","decode","verify2","verify3","verify","prefill8","prefill16"};
                const int widths[]={TILE,1,2,3,4,8,PREFILL};
                int modes=sizeof(widths)/sizeof(widths[0]);
                // Rotate order to avoid assigning a cold first pass to one width.
                for (int r=0;r<RUNS;r++) for (int i=0;i<modes;i++) {
                    int n=(i+r)%modes;
                    if (profile(trace,names[n],pos,widths[n],n<=TILE ? n : 0,tokens+pos,r)) return 1;
                }
            }
            if (pos<516 && forward(tokens+pos,pos,4,0,NULL)) return 1;
        }
    }
    return 0;
}
