#import "../src/kernels/gptoss-metal.h"

static int check_winners(id<MTLLibrary> lib) {
    Pipeline winners=pipeline(lib,@"winners");
    enum { count=201088 };
    Buffer logits=alloc_buffer(count*4), candidates=alloc_buffer(count/128*4);
    float *scores=logits.contents;
    for (int i=0;i<count;i++) scores[i]=-42;
    scores[31]=scores[32]=1;
    scores[count-1]=2;
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    bind_buffers(enc,@[logits,candidates]);
    launch(enc,winners,count/128);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.error) return 1;
    uint32_t *ids=candidates.contents;
    for (int i=0;i<count/128;i++) {
        unsigned expected=i==0 ? 31 : i==count/128-1 ? count-1 : i*128;
        if (ids[i]!=expected) return 1;
    }
    puts("Metal vocabulary ties and final token passed");
    return 0;
}

static int check_linear(id<MTLLibrary> lib) {
    Pipeline linear=pipeline(lib,@"linear");
    unsigned widths[]={1,127,128,129,2880,4096};
    for (int t=0;t<6;t++) @autoreleasepool {
        unsigned cols=widths[t], rows=4096;
        Buffer x=alloc_buffer(cols*4), w=alloc_buffer(rows*cols*2), y=alloc_buffer(rows*4);
        Buffer bias=alloc_buffer(rows*4), skip=alloc_buffer(rows*4);
        float *input=x.contents, *result=y.contents, *b=bias.contents, *s=skip.contents;
        uint16_t *weight=w.contents;
        for (int i=0;i<cols;i++) input[i]=(i%13-6)*.125f;
        for (int i=0;i<rows*cols;i++) weight[i]=0x3f00+(i%17)*8;
        for (int i=0;i<rows;i++) { b[i]=i%5; s[i]=i%7; }
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        bind_buffers(enc,@[w,x,y,bias,skip]);
        [enc setBytes:&cols length:4 atIndex:5];
        for (int i=0;i<32;i++) launch(enc,linear,rows/4);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
        for (int r=0;r<rows;r++) {
            float sum=0;
            for (int i=0;i<cols;i++) {
                union { uint32_t bits; float value; } f={.bits=(uint32_t)weight[r*cols+i]<<16};
                sum+=input[i]*f.value;
            }
            if (result[r]!=sum+b[r]+s[r]) return 1;
        }
        printf("Chapel BF16 %u x %u passed, %.1f us\n",rows,cols,
               (cmd.GPUEndTime-cmd.GPUStartTime)*1e6/32);
    }
    return 0;
}

static int unused_rows_are_zero(Buffer result,int rows,int batch) {
    const uint32_t *bits=result.contents;
    for (int i=batch*rows;i<result.length/sizeof(*bits);i++) if (bits[i]) return 0;
    return 1;
}

// Compare all live rows against independent Chapel projections.
static int check_projections(id<MTLLibrary> lib,const GptAttention *a,int batch) {
    Pipeline fused=pipeline(lib,@"qkv"), linear=pipeline(lib,@"linear");
    unsigned rows[]={4096,512,512,2880};
    const unsigned short *w[]={a->q,a->k,a->v,a->out};
    const float *bias[]={a->qb,a->kb,a->vb,a->ob};
    enum { capacity=16 };
    Buffer x=alloc_buffer(capacity*2880*4), mix=alloc_buffer(capacity*4096*4), zero=alloc_buffer(4096*4);
    Buffer ref[4], result[4];
    for (int i=0;i<capacity*2880;i++) ((float *)x.contents)[i]=i<batch*2880 ? sinf(i*.031f) : NAN;
    for (int i=0;i<capacity*4096;i++) ((float *)mix.contents)[i]=i<batch*4096 ? cosf(i*.011f) : NAN;
    int count=batch>=2 ? 4 : 3;
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for (int i=0;i<count;i++) {
        unsigned cols=i==3 ? 4096 : GPT_WIDTH;
        ref[i]=alloc_buffer(batch*rows[i]*4);
        result[i]=alloc_buffer(capacity*rows[i]*4);
        memset(result[i].contents,0,capacity*rows[i]*4);
        weights(enc,w[i],rows[i]*cols*2,0);
        [enc setBuffer:i==3 ? mix : x offset:0 atIndex:1];
        [enc setBuffer:ref[i] offset:0 atIndex:2];
        weights(enc,bias[i],rows[i]*4,3);
        [enc setBuffer:i==3 ? x : zero offset:0 atIndex:4];
        [enc setBytes:&cols length:4 atIndex:5];
        [enc setComputePipelineState:linear];
        [enc dispatchThreads:MTLSizeMake(rows[i]*8,batch,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    MTLSize group=MTLSizeMake(128,1,1);
    unsigned blocks=(batch+3)/4;
    if (batch>=2) {
        // The last reference above leaves all output projection inputs bound.
        [enc setBuffer:result[3] offset:0 atIndex:2];
        [enc setComputePipelineState:make_pipeline(lib,@"out_batch",batch)];
        [enc dispatchThreads:MTLSizeMake(2880*8,blocks,1) threadsPerThreadgroup:group];
    }
    bind_buffers(enc,@[x,zero]);
    for (int i=0;i<3;i++) {
        weights(enc,w[i],rows[i]*2880*2,2+i);
        weights(enc,bias[i],rows[i]*4,5+i);
        [enc setBuffer:result[i] offset:0 atIndex:8+i];
    }
    if (batch>=2) {
        [enc setComputePipelineState:make_pipeline(lib,@"qkv_batch",batch)];
        [enc dispatchThreads:MTLSizeMake(5120*8,blocks,1) threadsPerThreadgroup:group];
    } else {
        [enc setComputePipelineState:fused];
        [enc dispatchThreads:MTLSizeMake(5120*8,batch,1) threadsPerThreadgroup:group];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
    for (int i=0;i<count;i++)
        if (memcmp(result[i].contents,ref[i].contents,rows[i]*batch*4) ||
            !unused_rows_are_zero(result[i],rows[i],batch)) {
            fprintf(stderr,"Projection %d differs at batch %d\n",i,batch);
            return 1;
        }
    printf("Chapel projections match at batch %d\n",batch);
    return 0;
}

// Compare every logit with the previous projection, including the transposed
// four-token head. Time only GPU work after the weights have been touched.
static int check_vocab(id<MTLLibrary> lib,const unsigned short *w) {
    enum { rows=201088, cols=2880 };
    Pipeline linear=pipeline(lib,@"linear"), head=pipeline(lib,@"head4"), vocab=pipeline(lib,@"vocab");
    Buffer x=alloc_buffer(4*cols*4), zero=alloc_buffer(rows*4);
    Buffer ref=alloc_buffer(4*rows*4), got=alloc_buffer(4*rows*4);
    unsigned width=cols;
    for (int batch=1;batch<=4;batch++) {
        Pipeline tiledVocab=batch>=2 ? make_pipeline(lib,@"vocab_batch",batch) : nil;
        memset(got.contents,0,4*rows*4);
        // Poison unused states so a short tile cannot silently mix
        // in data left by an earlier request.
        for (int i=0;i<4*cols;i++)
            ((float *)x.contents)[i]=i<batch*cols ? sinf(i*.031f) : NAN;
        double ms[2];
        for (int run=0;run<4;run++) @autoreleasepool {
            int test=run%2, repeats=run<2 ? 1 : 8;
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            weights(enc,w,rows*cols*2,0);
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:test ? got : ref offset:0 atIndex:2];
            if (!test && batch<4) {
                [enc setBuffer:zero offset:0 atIndex:3];
                [enc setBuffer:zero offset:0 atIndex:4];
                [enc setBytes:&width length:4 atIndex:5];
            }
            BOOL tiled=test && batch>=2;
            Pipeline path=test ? (tiled ? tiledVocab : vocab) : (batch==4 ? head : linear);
            [enc setComputePipelineState:path];
            MTLSize grid=!test && batch==4 ? MTLSizeMake(rows*32,1,1) :
                MTLSizeMake(rows*8,tiled ? 1 : batch,1);
            for (int i=0;i<repeats;i++)
                [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
            ms[test]=(cmd.GPUEndTime-cmd.GPUStartTime)*1000/repeats;
        }
        if (!unused_rows_are_zero(got,rows,batch)) return 1;
        float *a=ref.contents,*b=got.contents;
        for (int t=0;t<batch;t++) for (int i=0;i<rows;i++)
            if (a[batch==4 ? i*4+t : t*rows+i]!=b[t*rows+i]) {
                fprintf(stderr,"Vocabulary mismatch at batch %d token %d row %d\n",batch,t,i);
                return 1;
            }
        printf("Chapel vocabulary batch %d passed, reference %.2f ms, specialized %.2f ms\n",
               batch,ms[0],ms[1]);
    }
    return 0;
}

// Exercise all 256 pairs of E2M1 nibbles in each byte of a packed word.
// Only rank zero contributes. Isolate the two halves in separate passes
// so a swapped byte or sign cannot be hidden by another product.
static int check_mxfp4(Pipeline projection,BOOL packed) {
    size_t vec=GPT_WIDTH*sizeof(float);
    Buffer weights=alloc_buffer(GPT_WIDTH*GPT_ROW), zero=alloc_buffer(vec);
    Buffer hidden=alloc_buffer(GPT_TOP*vec), ids=alloc_buffer(16);
    Buffer scores=alloc_buffer(16), out=alloc_buffer(vec);
    memset(weights.contents,0,weights.length);
    memset(zero.contents,0,vec);
    memset(ids.contents,0,16);
    memcpy(scores.contents,(float[]){1,0,0,0},16);
    for (int i=0;i<GPT_WIDTH;i++) {
        int block=i%(GPT_WIDTH/32);
        unsigned char *p=(unsigned char *)weights.contents+i*GPT_ROW+block*17;
        p[0]=125+i%5;
        p[1+(i/256)%4+4*(i%4)]=i&255;
    }
    Buffer input=weights;
    if (packed) {
        input=alloc_buffer(weights.length);
        pack_experts(input.contents,weights.contents,GPT_WIDTH);
    }
    for (int half=0;half<2;half++) {
        float *x=hidden.contents;
        memset(x,0,hidden.length);
        for (int j=0;j<GPT_WIDTH;j++)
            if (j%32/16==half) x[j]=1+j%16;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        bind_buffers(enc,@[input,zero,hidden,ids,scores,zero,out]);
        launch(enc,projection,GPT_EXPERT_TILES);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) return 1;
        for (int i=0;i<GPT_WIDTH;i++) {
            const unsigned char *row=(const unsigned char *)weights.contents+i*GPT_ROW;
            if (((float *)out.contents)[i]!=gpt_dot(row,x)) {
                fprintf(stderr,"MXFP4 mismatch at row %d, half %d\n",i,half);
                return 1;
            }
        }
    }
    printf("Metal MXFP4 %s rows match scalar dot products\n",packed?"packed":"GGUF");
    return 0;
}

static int check(const GptMoe *m,int layer) {
    const size_t vec=GPT_WIDTH*sizeof(float), matrix=GPT_WIDTH*GPT_EXPERTS*GPT_ROW;
    Buffer x=alloc_buffer(vec), norm=alloc_buffer(vec), ids=alloc_buffer(16), scores=alloc_buffer(16);
    Buffer hidden=alloc_buffer(vec*4), out=alloc_buffer(vec), separate=alloc_buffer(vec);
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
        [enc setBuffer:separate offset:0 atIndex:2];
        // Use the same reduction width for a bitwise normalization check.
        int width=route.maxTotalThreadsPerThreadgroup>=1024 && run ? 1024 : 256;
        dispatch(enc,rms,width);
        weights(enc,m->router,vec*32,1);
        weights(enc,m->router_bias,32*4,2);
        [enc setBuffer:ids offset:0 atIndex:3];
        [enc setBuffer:scores offset:0 atIndex:4];
        weights(enc,m->norm,vec,5);
        [enc setBuffer:norm offset:0 atIndex:6];
        dispatch(enc,route,width);
        weights(enc,m->gate,matrix,0);
        weights(enc,m->up,matrix,1);
        weights(enc,m->gate_bias,vec*32,2);
        weights(enc,m->up_bias,vec*32,3);
        [enc setBuffer:norm offset:0 atIndex:4];
        [enc setBuffer:ids offset:0 atIndex:5];
        [enc setBuffer:hidden offset:0 atIndex:6];
        for (int i=0;i<repeats;i++) launch(enc,gate,GPT_EXPERT_TILES);
        weights(enc,m->down,matrix,0);
        weights(enc,m->down_bias,vec*32,1);
        [enc setBuffer:hidden offset:0 atIndex:2];
        [enc setBuffer:ids offset:0 atIndex:3];
        [enc setBuffer:scores offset:0 atIndex:4];
        [enc setBuffer:x offset:0 atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        for (int i=0;i<repeats;i++) launch(enc,down,GPT_EXPERT_TILES);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@",cmd.error); return 1; }
        if (memcmp(separate.contents,norm.contents,vec)) {
            fprintf(stderr,"Fused RMS mismatch at layer %d, width %d\n",layer,width);
            return 1;
        }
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

// A grouped kernel must keep separate softmax statistics for every
// query head, including the first chunk's learned attention sink.
static int check_grouped_attention(void) {
    enum { batch=4, capacity=1024 };
    Buffer q=alloc_buffer(batch*4096*4), sinks=alloc_buffer(64*4);
    Buffer keys=alloc_buffer(capacity*512*4), values=alloc_buffer(capacity*512*4);
    for (int i=0;i<batch*4096;i++) ((float *)q.contents)[i]=sinf(i*.371f);
    for (int i=0;i<64;i++) ((float *)sinks.contents)[i]=cosf(i*.35f);
    for (int i=0;i<capacity*512;i++) {
        ((float *)keys.contents)[i]=(i*37%317-158)*.01f;
        ((float *)values.contents)[i]=(i*11%257-127)*.01f;
    }
    unsigned lengths[]={129,509,513,1021};
    for (int i=0;i<4;i++) @autoreleasepool {
        unsigned count=lengths[i], chunks=(count+127)/128;
        size_t bytes=batch*chunks*64*66*sizeof(float);
        Buffer ref=alloc_buffer(bytes), got=alloc_buffer(bytes);
        memset(got.contents,0xff,bytes);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        bind_buffers(enc,@[q,keys,values,sinks,ref]);
        [enc setBytes:&count length:4 atIndex:5];
        [enc setComputePipelineState:attention];
        [enc dispatchThreadgroups:MTLSizeMake(64*chunks,batch,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc setBuffer:got offset:0 atIndex:4];
        dispatch_attention(enc,chunks,batch);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error || memcmp(ref.contents,got.contents,bytes)) {
            NSLog(@"Grouped attention mismatch at %u: %@",count,cmd.error);
            return 1;
        }
    }
    puts("Grouped attention matches every single-head partial, peak and mass");
    return 0;
}

// With zero queries and sinks, every cached value and the sink have equal mass.
// A ramp in V distinguishes a dropped partition from a duplicated one.
static int check_attention(id<MTLLibrary> lib) {
    prepare_attention(lib);
    if (check_grouped_attention()) return 1;
    Pipeline merge=pipeline(lib,@"merge_attention");
    Buffer q=alloc_buffer(4096*4), sinks=alloc_buffer(64*4), out=alloc_buffer(4096*4);
    Buffer kv=alloc_buffer(131072*512*4), parts=alloc_buffer(1024*64*66*4);
    float *v=kv.contents;
    for (int p=0;p<131072;p++) for (int i=0;i<512;i++) v[p*512+i]=(p%257)*.01f+i*.001f;
    unsigned lengths[]={1,31,32,33,127,128,129,512,513,4097,131071,131072};
    for (int j=0;j<sizeof(lengths)/sizeof(lengths[0]);j++) @autoreleasepool {
        unsigned count=lengths[j], chunks=(count+127)/128;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        bind_buffers(enc,@[q,kv,kv,sinks,chunks==1 ? out : parts]);
        [enc setBytes:&count length:4 atIndex:5];
        dispatch_attention(enc,chunks,1);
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
    if (argc!=2 || metal_session() || gpt_open(argv[1],&g)) return 1;
    int bad=0;
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if (!gpu) { fprintf(stderr,"Metal unavailable\n"); return 1; }
        printf("%s\n",gpu.name.UTF8String);
        queue=[gpu newCommandQueue];
        NSError *error=nil;
        id<MTLLibrary> lib=gpt_library(&error);
        if (!lib) { NSLog(@"%@",error); return 1; }
        for (int batch=1;batch<=16;batch=batch<4 ? batch+1 : batch*2)
            if (check_projections(lib,&g.attn[0],batch)) return 1;
        if (check_vocab(lib,g.output) ||
            check_winners(lib) || check_linear(lib) || check_attention(lib)) return 1;
        gate=pipeline(lib,@"gate_up");
        down=pipeline(lib,@"down_mix");
        if (check_mxfp4(down,NO)) return 1;
        packedExperts=YES;
        id<MTLLibrary> packed=gpt_library(&error);
        packedExperts=NO;
        if (!packed) { NSLog(@"%@",error); return 1; }
        if (check_mxfp4(pipeline(packed,@"down_mix"),YES)) return 1;
        rms=pipeline(lib,@"rms");
        route=pipeline(lib,@"route");
        for (int l=0;l<GPT_LAYERS;l+=GPT_LAYERS-1) {
            if (check(&g.layers[l],l)) { bad=1; break; }
        }
    }
    gpt_close(&g);
    return bad;
}
