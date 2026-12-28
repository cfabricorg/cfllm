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
    for (int b=2;b<=TILE;b++) {
        if (p==qkvBatch[b]) return @"qkvBatch";
        if (p==outBatch[b]) return @"outBatch";
        if (p==vocabBatch[b]) return @"vocabBatch";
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

// Compare entire prompt passes, including routing and the final full head.
// Run the original kernel over exactly the same batch, not serial prefill.
static int compare_prefill(BOOL widths,BOOL compareDown) {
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
    NSData *reference=nil;
    int choices=widths ? 3 : 2;
    puts(widths ? "trial,width,tokens,seconds" : "trial,paired,tokens,seconds");
    for (int r=0;r<RUNS;r++) for (int k=0;k<choices;k++) @autoreleasepool {
        int choice=(r+k)%choices, cached;
        int usePair=widths || choice;
        promptWidth=widths ? TILE<<choice : PREFILL;
        gateBatch=usePair || compareDown ? paired : gate;
        downBatch=usePair || !compareDown ? pairedDown : nil;
        cachedPrompt=nil;
        double start=now();
        if (prefill(tokens,0,&cached)<0 || cached) return 1;
        double elapsed=now()-start;
        if (!reference) reference=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
        if (memcmp(reference.bytes,logits.contents,reference.length)) {
            fprintf(stderr,"Prefill logits changed in trial %d\n",r);
            return 1;
        }
        printf("%d,%d,%lu,%.6f\n",r,widths ? promptWidth : usePair,(unsigned long)tokens.count,elapsed);
        fflush(stdout);
    }
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        BOOL widths=argc==3 && !strcmp(argv[2],"--compare-widths");
        BOOL compareDown=argc==3 && !strcmp(argv[2],"--compare-down");
        BOOL compare=widths || compareDown || (argc==3 && !strcmp(argv[2],"--compare-experts"));
        context=compare ? 65536 : 1024;
        if ((!compare && argc!=2) || setup(argv[1])) return 1;
        if (compare) return compare_prefill(widths,compareDown);
        Trace *trace=[Trace new];
        if (![trace prepare]) { fprintf(stderr,"Metal stage timestamps unavailable\n"); return 1; }
        fprintf(stderr,"%s, full vocabulary, four-token tile\n",gpu.name.UTF8String);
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
                const char *names[]={"prefill","decode","verify2","verify3","verify"};
                // Rotate order to avoid assigning a cold first pass to one width.
                for (int r=0;r<RUNS;r++) for (int i=0;i<5;i++) {
                    int n=(i+r)%5;
                    if (profile(trace,names[n],pos,n ? n : TILE,n,tokens+pos,r)) return 1;
                }
            }
            if (pos<516 && forward(tokens+pos,pos,4,0,NULL)) return 1;
        }
    }
    return 0;
}
