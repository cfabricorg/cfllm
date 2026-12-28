#import "../src/kernels/gptoss-metal.h"

static int check(const GptMoe *m,int layer) {
    const size_t vec=GPT_WIDTH*sizeof(float), matrix=GPT_WIDTH*GPT_EXPERTS*GPT_ROW;
    Buffer x=alloc_buffer(vec), norm=alloc_buffer(vec), ids=alloc_buffer(16), scores=alloc_buffer(16);
    Buffer hidden=alloc_buffer(vec*4), out=alloc_buffer(vec);
    float *input=x.contents, ref[GPT_WIDTH];
    for (int i=0;i<GPT_WIDTH;i++) input[i]=sinf(i*.031f);
    int expected[4]; float prob[4], normalized[GPT_WIDTH];
    gpt_route(m,input,normalized,expected,prob);
    gpt_moe(m,input,ref);
    for (int run=0;run<2;run++) @autoreleasepool {
        int repeats=run ? 100 : 1;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        [enc setBuffer:x offset:0 atIndex:0];
        weights(enc,m->norm,vec,1);
        [enc setBuffer:norm offset:0 atIndex:2];
        dispatch(enc,rms,32);
        [enc setBuffer:norm offset:0 atIndex:0];
        weights(enc,m->router,vec*32,1);
        weights(enc,m->router_bias,32*4,2);
        [enc setBuffer:ids offset:0 atIndex:3];
        [enc setBuffer:scores offset:0 atIndex:4];
        dispatch(enc,route,256);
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
        for (int i=0;i<4;i++) {
            if (((int *)ids.contents)[i]!=expected[i] ||
                !(fabsf(((float *)scores.contents)[i]-prob[i])<1e-4f)) return 1;
        }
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

// With zero queries and sinks, every cached value and the sink have equal mass.
// A ramp in V distinguishes a dropped partition from a duplicated one.
static int check_attention(id<MTLLibrary> lib) {
    Pipeline attn=pipeline(lib,@"attention"), merge=pipeline(lib,@"merge_attention");
    Buffer q=alloc_buffer(4096*4), sinks=alloc_buffer(64*4), out=alloc_buffer(4096*4);
    Buffer kv=alloc_buffer(131072*512*4), parts=alloc_buffer(1024*64*66*4);
    float *v=kv.contents;
    for (int p=0;p<131072;p++) for (int i=0;i<512;i++) v[p*512+i]=(p%257)*.01f+i*.001f;
    unsigned lengths[]={128,129,4097,131071,131072};
    for (int j=0;j<5;j++) @autoreleasepool {
        unsigned count=lengths[j], chunks=(count+127)/128;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        bind_buffers(enc,@[q,kv,kv,sinks,chunks==1 ? out : parts]);
        [enc setBytes:&count length:4 atIndex:5];
        launch(enc,attn,64*chunks);
        if (chunks>1) {
            bind_buffers(enc,@[parts,out]);
            [enc setBytes:&chunks length:4 atIndex:2];
            launch(enc,merge,64);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
        double sum=0;
        for (int p=0;p<count;p++) sum+=(p%257)*.01;
        for (int i=0;i<4096;i++) {
            double expected=(sum+count*(i/512*64+i%64)*.001)/(count+1);
            if (!(fabs(((float *)out.contents)[i]-expected)<1e-5)) return 1;
        }
        printf("Metal attention %u tokens passed\n",count);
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
        if (check_attention(lib)) return 1;
        gate=pipeline(lib,@"gate_up");
        down=pipeline(lib,@"down_mix");
        rms=pipeline(lib,@"rms");
        route=pipeline(lib,@"route");
        for (int l=0;l<GPT_LAYERS;l+=GPT_LAYERS-1) {
            if (check(&g.layers[l],l)) { bad=1; break; }
        }
    }
    gpt_close(&g);
    return bad;
}
