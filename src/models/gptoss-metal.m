#import "../kernels/gptoss-metal.h"

enum { VOCAB=201088, TILE=4 };
extern int gpt_draft(const int *,int,int *,int);
extern int gpt_verified(const int *,const int *,int);
static int tileWidth=TILE;
static int context;
static GptWeights g;
static Pipeline qkv4, out4, qkvBias, outBias;
static Pipeline qkv, linear, vocab, vocab4, winners, rope, attention, merge;
static Buffer partials, state, residual, norm, q, k, v, mix, ids, scores, hidden, zeros, logits, candidates;
static Buffer keys[GPT_LAYERS], values[GPT_LAYERS];
static id<MTLComputeCommandEncoder> enc;

// Fixed arguments retain their Metal views for the lifetime of the GGUF
// mapping. KV buffers can move on growth, so bind those at dispatch time.
typedef struct {
    Buffer buf[11];
    NSUInteger offset[11];
} Bindings;

typedef struct {
    Bindings rms, qkv, out, route, gate, down;
    Buffer sinks;
    NSUInteger sinksOffset;
} LayerBindings;

static LayerBindings layers[GPT_LAYERS];
static Bindings finalRms, head, winnersArgs;

static Buffer view(const void *p,size_t size,NSUInteger *offset) {
    size_t mask=getpagesize()-1;
    *offset=(uintptr_t)p&mask;
    Buffer b=[gpu newBufferWithBytesNoCopy:(void *)((uintptr_t)p-*offset)
        length:(size+*offset+mask)&~mask options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { fprintf(stderr,"Cannot bind %zu bytes on Metal\n",size); exit(1); }
    return b;
}

static void tensor(Bindings *args,int slot,const void *p,size_t size) {
    args->buf[slot]=view(p,size,&args->offset[slot]);
}

static void bind_args(const Bindings *args,int count) {
    [enc setBuffers:args->buf offsets:args->offset withRange:NSMakeRange(0,count)];
}

static void prepare_bindings(void) {
    for (int l=0;l<GPT_LAYERS;l++) {
        LayerBindings *b=&layers[l];
        const GptAttention *a=&g.attn[l];
        const GptMoe *m=&g.layers[l];
        b->rms.buf[0]=state;
        tensor(&b->rms,1,a->norm,2880*4);
        b->rms.buf[2]=norm;
        b->qkv.buf[0]=norm;
        b->qkv.buf[1]=zeros;
        tensor(&b->qkv,2,a->q,4096*2880*2);
        tensor(&b->qkv,3,a->k,512*2880*2);
        tensor(&b->qkv,4,a->v,512*2880*2);
        tensor(&b->qkv,5,a->qb,4096*4);
        tensor(&b->qkv,6,a->kb,512*4);
        tensor(&b->qkv,7,a->vb,512*4);
        b->qkv.buf[8]=q;
        b->qkv.buf[9]=k;
        b->qkv.buf[10]=v;
        b->sinks=view(a->sinks,64*4,&b->sinksOffset);

        tensor(&b->out,0,a->out,2880*4096*2);
        b->out.buf[1]=mix;
        b->out.buf[2]=residual;
        tensor(&b->out,3,a->ob,2880*4);
        b->out.buf[4]=state;

        b->route.buf[0]=residual;
        tensor(&b->route,1,m->router,32*2880*4);
        tensor(&b->route,2,m->router_bias,32*4);
        b->route.buf[3]=ids;
        b->route.buf[4]=scores;
        tensor(&b->route,5,m->norm,2880*4);
        b->route.buf[6]=norm;

        int matrix=GPT_ROW*2880*32;
        tensor(&b->gate,0,m->gate,matrix);
        tensor(&b->gate,1,m->up,matrix);
        tensor(&b->gate,2,m->gate_bias,2880*32*4);
        tensor(&b->gate,3,m->up_bias,2880*32*4);
        b->gate.buf[4]=norm;
        b->gate.buf[5]=ids;
        b->gate.buf[6]=hidden;

        tensor(&b->down,0,m->down,matrix);
        tensor(&b->down,1,m->down_bias,2880*32*4);
        b->down.buf[2]=hidden;
        b->down.buf[3]=ids;
        b->down.buf[4]=scores;
        b->down.buf[5]=residual;
        b->down.buf[6]=state;
    }
    finalRms.buf[0]=state;
    tensor(&finalRms,1,g.norm,2880*4);
    finalRms.buf[2]=norm;
    tensor(&head,0,g.output,VOCAB*2880*2);
    head.buf[1]=norm;
    head.buf[2]=logits;
    winnersArgs.buf[0]=logits;
    winnersArgs.buf[1]=candidates;
}

static void grid(Pipeline p,int threads,int group,int batch) {
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(threads,batch,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}

static void single_group(Pipeline p,int batch) {
    int width=p.maxTotalThreadsPerThreadgroup>=1024 ? 1024 : 256;
    grid(p,width,width,batch);
}

// CFabric's matrix tile needs aligned ushort4 loads. For a sliced
// weight, keep the packed vector dot order used by single-token decode.
static BOOL matrix_tile(int batch,const unsigned short *w) {
    return batch>=3 && !((uintptr_t)w & 7);
}

static void project_output(int l,int batch) {
    unsigned cols=4096;
    bind_args(&layers[l].out,5);
    if (matrix_tile(batch,g.attn[l].out)) {
        launch(enc,out4,2880/4);
        grid(outBias,2880,128,batch);
    } else {
        [enc setBytes:&cols length:4 atIndex:5];
        grid(linear,2880*8,128,batch);
    }
}

static void block(int l,unsigned pos,int batch) {
    GptAttention *a=&g.attn[l];
    const LayerBindings *b=&layers[l];
    bind_args(&b->rms,3);
    single_group(rms,batch);
    bind_args(&b->qkv,11);
    // Three live rows also fit the four-state Chapel tile. Only live
    // rows receive bias, rotary embeddings and KV writes.
    if (matrix_tile(batch,a->q) && matrix_tile(batch,a->k) && matrix_tile(batch,a->v)) {
        launch(enc,qkv4,5120/4);
        grid(qkvBias,5120,128,batch);
    } else grid(qkv,5120*8,128,batch);
    // Batch rows with the same chunk count. A full local ring must
    // advance serially so later writes cannot evict an earlier query's KV.
    for (int t=0;t<batch;) {
        unsigned count=l%2 || pos<128 ? pos+1 : 128;
        unsigned chunks=(count+127)/128;
        int rows=MIN(batch-t,128-(int)(pos%128));
        if (!(l%2) && pos>=128) rows=1;
        if (chunks>1) rows=MIN(rows,(int)(partials.length/(chunks*64*66*4)));
        [enc setBuffer:q offset:t*4096*4 atIndex:0];
        [enc setBuffer:k offset:t*512*4 atIndex:1];
        [enc setBuffer:v offset:t*512*4 atIndex:2];
        [enc setBuffer:keys[l] offset:0 atIndex:3];
        [enc setBuffer:values[l] offset:0 atIndex:4];
        unsigned position[]={pos,l%2 ? pos : pos%128};
        [enc setBytes:position length:8 atIndex:5];
        grid(rope,72*32,128,rows);
        // The rotated query remains bound at slot zero.
        [enc setBuffer:keys[l] offset:0 atIndex:1];
        [enc setBuffer:values[l] offset:0 atIndex:2];
        [enc setBuffer:b->sinks offset:b->sinksOffset atIndex:3];
        [enc setBuffer:chunks==1 ? mix : partials offset:chunks==1 ? t*4096*4 : 0 atIndex:4];
        [enc setBytes:&count length:4 atIndex:5];
        grid(attention,64*chunks*128,128,rows);
        if (chunks>1) {
            [enc setBuffer:partials offset:0 atIndex:0];
            [enc setBuffer:mix offset:t*4096*4 atIndex:1];
            [enc setBytes:&chunks length:4 atIndex:2];
            grid(merge,64*32,128,rows);
        }
        t+=rows;
        pos+=rows;
    }
    project_output(l,batch);
    bind_args(&b->route,7);
    single_group(route,batch);
    bind_args(&b->gate,7);
    grid(gate,GPT_EXPERT_TILES*32,128,batch);
    bind_args(&b->down,7);
    grid(down,GPT_EXPERT_TILES*32,128,batch);
}

// Grow global KV only when a request reaches a new high-water mark.
// forward() waits for the previous command buffer before the CPU copies KV.
static void reserve_kv(int pos) {
    size_t bytes=keys[1].length;
    if ((pos+1)*512*sizeof(float)<=bytes) return;
    size_t size=MIN(context*512*sizeof(float),bytes*2);
    for (int l=1;l<GPT_LAYERS;l+=2) {
        Buffer nextKeys=alloc_buffer(size), nextValues=alloc_buffer(size);
        memcpy(nextKeys.contents,keys[l].contents,bytes);
        memcpy(nextValues.contents,values[l].contents,bytes);
        keys[l]=nextKeys;
        values[l]=nextValues;
    }
}

// Predict either the final prompt row, every verification row, or none.
static int forward(const int *tokens,int pos,int batch,int predict,int *out) {
    @autoreleasepool {
        if (pos<0 || batch<1 || batch>TILE || pos+batch>context) return 1;
        reserve_kv(pos+batch-1);
        uint32_t *dst=state.contents;
        for (int t=0;t<batch;t++) {
            int token=tokens[t];
            if (token<0 || token>=VOCAB) return 1;
            for (int i=0;i<2880;i++) dst[t*2880+i]=(uint32_t)g.embedding[token*2880+i]<<16;
        }
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        enc=[cmd computeCommandEncoder];
        for (int l=0;l<GPT_LAYERS;l++) block(l,pos,batch);
        if (predict) {
            finalRms.offset[0]=(batch-predict)*2880*4;
            bind_args(&finalRms,3);
            single_group(rms,predict);
            bind_args(&head,3);
            // The four-row buffers already have room for a spare state.
            // Each dot is independent. Only reduce winners for live rows.
            if (matrix_tile(predict,g.output)) launch(enc,vocab4,VOCAB/4);
            else grid(vocab,VOCAB*8,128,predict);
            bind_args(&winnersArgs,2);
            grid(winners,VOCAB/4,128,predict);
        }
        [enc endEncoding];
        enc=nil;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (!cmd || cmd.error) { NSLog(@"%@",cmd.error); return 1; }
        for (int t=0;t<predict;t++) {
            float *s=(float *)logits.contents+t*VOCAB;
            uint32_t *bestIds=(uint32_t *)candidates.contents+t*(VOCAB/128);
            int best=0;
            for (int i=0;i<VOCAB/128;i++) {
                if (bestIds[i]>=VOCAB) return 1;
                if (s[bestIds[i]]>s[best]) best=bestIds[i];
            }
            if (!isfinite(s[best])) return 1;
            out[t]=best;
        }
        return 0;
    }
}

// Global KV past the accepted prefix is unreachable. Local KV wraps,
// so save the slots speculative rows could evict and restore rejected ones.
static void ring_slots(int pos,int first,int count,BOOL restore) {
    static float saved[TILE][GPT_LAYERS/2][2][512];
    for (int t=first;t<count;t++) {
        if (pos+t<128) continue;
        int offset=((pos+t)%128)*512;
        for (int l=0;l<GPT_LAYERS;l+=2) {
            float *k=(float *)keys[l].contents+offset;
            float *v=(float *)values[l].contents+offset;
            float (*slot)[512]=saved[t][l/2];
            if (restore) {
                memcpy(k,slot[0],sizeof(slot[0]));
                memcpy(v,slot[1],sizeof(slot[1]));
            } else {
                memcpy(slot[0],k,sizeof(slot[0]));
                memcpy(slot[1],v,sizeof(slot[1]));
            }
        }
    }
}

static int verify(const int *input,int pos,int count,int *output) {
    if (count>1) ring_slots(pos,1,count,NO);
    if (forward(input,pos,count,count,output)) return -1;
    int used=count==1 ? 1 : gpt_verified(input,output,count);
    if (used<count) ring_slots(pos,used,count,YES);
    return used;
}

// The server has one worker. Global layers retain the prefix in place.
// Preserve the local rings before generation overwrites their last 128 slots.
static NSArray<NSNumber *> *cachedPrompt;
static int cachedNext;
static NSData *cachedOutput;
static BOOL cachedStop;
typedef unsigned char LocalKV[GPT_LAYERS/2][2][128*512*sizeof(float)];
static LocalKV promptKV, prefixKV;
static int prefixLength;

static void local_snapshot(LocalKV localKV,BOOL restore,int positions) {
    size_t bytes=MIN(positions,128)*512*sizeof(float);
    for (int l=0;l<GPT_LAYERS;l+=2) {
        if (restore) {
            memcpy(keys[l].contents,localKV[l/2][0],bytes);
            memcpy(values[l].contents,localKV[l/2][1],bytes);
        } else {
            memcpy(localKV[l/2][0],keys[l].contents,bytes);
            memcpy(localKV[l/2][1],values[l].contents,bytes);
        }
    }
}

static int prefill(NSArray<NSNumber *> *tokens,int split,int *cached) {
    int pos=0, next=cachedNext;
    while (pos<tokens.count && pos<cachedPrompt.count &&
           tokens[pos].intValue==cachedPrompt[pos].intValue) pos++;
    // Only the exact prompt has a saved prediction. Shorter requests
    // must evaluate their final token even if every input ID matched.
    if (pos==tokens.count && pos<cachedPrompt.count) pos--;
    BOOL rewind=pos<cachedPrompt.count && cachedPrompt.count>128;
    if (rewind) {
        // After the ring wraps, only its exact snapshot end is usable.
        if (pos>=prefixLength) pos=prefixLength;
        else if (prefixLength>128) pos=0;
    }
    // The live ring ends just before the last returned token. An exact
    // extension can use it in place. Otherwise restore the prompt snapshot.
    int live=cachedOutput ? (int)(cachedOutput.length/sizeof(int))-1 : 0;
    BOOL extend=live>0 && pos==cachedPrompt.count && pos+live<tokens.count;
    if (extend) {
        const int *prior=cachedOutput.bytes;
        for (int i=0;i<live;i++) {
            if (prior[i]!=tokens[pos+i].intValue) { extend=NO; break; }
        }
    }
    if (extend) pos+=live;
    else if (pos) local_snapshot(rewind ? prefixKV : promptKV,YES,pos);
    *cached=pos;
    if (pos==tokens.count) return next;
    cachedPrompt=nil;
    cachedOutput=nil;
    // Keep one extra ring before the last question. For a single long
    // message, checkpoint the start of its final 128-token chunk.
    if (tokens.count<=128) split=0;
    else if (!split) split=((int)tokens.count-1)/128*128;
    if (prefixLength>pos || !split) prefixLength=0;
    while (pos<tokens.count) {
        if (split && split<=pos) {
            if (prefixLength!=split) {
                local_snapshot(prefixKV,NO,pos);
                prefixLength=pos;
            }
            split=0;
        }
        int input[TILE], n=MIN(tileWidth,tokens.count-pos);
        if (split) n=MIN(n,split-pos);
        for (int i=0;i<n;i++) input[i]=tokens[pos+i].intValue;
        if (forward(input,pos,n,pos+n==tokens.count,&next)) return -1;
        pos+=n;
    }
    local_snapshot(promptKV,NO,pos);
    cachedPrompt=[tokens copy];
    cachedNext=next;
    return next;
}

static int setup(const char *path) {
    if (gpt_open(path,&g)) return 1;
    gpu=MTLCreateSystemDefaultDevice();
    if (!gpu) { fprintf(stderr,"Metal unavailable\n"); return 1; }
    queue=[gpu newCommandQueue];
    NSError *error=nil;
    id<MTLLibrary> lib=gpt_library(&error);
    if (!lib) { NSLog(@"%@",error); return 1; }
    gate=pipeline(lib,@"gate_up");
    down=pipeline(lib,@"down_mix");
    rms=pipeline(lib,@"rms");
    route=pipeline(lib,@"route");
    qkv=pipeline(lib,@"qkv");
    qkv4=pipeline(lib,@"qkv4");
    qkvBias=pipeline(lib,@"qkv_bias");
    out4=pipeline(lib,@"out4");
    outBias=pipeline(lib,@"out_bias");
    vocab=pipeline(lib,@"vocab");
    vocab4=pipeline(lib,@"vocab4");
    linear=pipeline(lib,@"linear");
    winners=pipeline(lib,@"winners");
    candidates=alloc_buffer(TILE*(VOCAB/128)*4);
    rope=pipeline(lib,@"rope");
    attention=pipeline(lib,@"attention");
    merge=pipeline(lib,@"merge_attention");
    partials=alloc_buffer(((context+127)/128)*64*66*4);
    state=alloc_buffer(TILE*2880*4); residual=alloc_buffer(TILE*2880*4); norm=alloc_buffer(TILE*2880*4);
    q=alloc_buffer(TILE*4096*4); k=alloc_buffer(TILE*512*4); v=alloc_buffer(TILE*512*4); mix=alloc_buffer(TILE*4096*4);
    ids=alloc_buffer(TILE*16); scores=alloc_buffer(TILE*16); hidden=alloc_buffer(TILE*4*2880*4);
    logits=alloc_buffer(TILE*VOCAB*4); zeros=alloc_buffer(4096*4);
    prepare_bindings();
    for (int l=0;l<GPT_LAYERS;l++) {
        int slots=l%2 ? MIN(context,1024) : 128;
        keys[l]=alloc_buffer(slots*512*4);
        values[l]=alloc_buffer(slots*512*4);
    }
    return 0;
}

static NSMutableArray<NSData *> *pieces;
static NSMutableDictionary<NSData *,NSNumber *> *ranks;
static NSRegularExpression *split;

// Token IDs follow merge frequency. Give canonical decimal pieces an
// ordered representation for the draft predictor, never for the model.
static int symbols[VOCAB], decimalToken[1000];

static int vocabulary(void) {
    for (int i=0;i<1000;i++) decimalToken[i]=-1;
    int decode[324];
    for (int i=0;i<324;i++) decode[i]=-1;
    int extra=256;
    for (int i=0;i<256;i++) {
        int direct=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
        decode[direct ? i : extra++]=i;
    }
    ranks=[NSMutableDictionary dictionary];
    pieces=[NSMutableArray array];
    long off=g.tokens_offset;
    for (int i=0;i<VOCAB;i++) @autoreleasepool {
        symbols[i]=i;
        long len;
        if (off>g.size-8) return 1;
        memcpy(&len,(char *)g.mapping+off,8);
        off+=8;
        if (len<=0 || len>1024 || len>g.size-off) return 1;
        NSString *s=[[NSString alloc] initWithBytes:(char *)g.mapping+off length:len encoding:NSUTF8StringEncoding];
        if (!s) return 1;
        off+=len;
        if (i>=199998) { [pieces addObject:[s dataUsingEncoding:NSUTF8StringEncoding]]; continue; }
        unsigned char bytes[1024];
        for (int j=0;j<s.length;j++) {
            unichar c=[s characterAtIndex:j];
            if (c>=324 || decode[c]<0) return 1;
            bytes[j]=decode[c];
        }
        NSData *p=[NSData dataWithBytes:bytes length:s.length];
        [pieces addObject:p];
        ranks[p]=@(i);
        if (p.length && p.length<=3 && (p.length==1 || bytes[0]!='0')) {
            int value=0;
            for (int j=0;j<p.length;j++) {
                if (bytes[j]<'0' || bytes[j]>'9') { value=-1; break; }
                value=10*value+bytes[j]-'0';
            }
            if (value>=0) {
                symbols[i]=VOCAB+value;
                decimalToken[value]=i;
            }
        }
    }
    NSString *re=@"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        @"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        @"\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    split=[NSRegularExpression regularExpressionWithPattern:re options:0 error:nil];
    return !split;
}

static int encode(NSString *text,NSMutableArray *tokens) {
    if (!text || text.length>context*8) return 1;
    for (NSTextCheckingResult *match in [split matchesInString:text options:0 range:NSMakeRange(0,text.length)]) {
        NSData *p=[[text substringWithRange:match.range] dataUsingEncoding:NSUTF8StringEncoding];
        if (ranks[p]) { [tokens addObject:ranks[p]]; continue; }
        if (p.length>4096) return 1;
        int offsets[4097], n=(int)p.length;
        for (int i=0;i<=n;i++) offsets[i]=i;
        while (n>1) @autoreleasepool {
            int best=VOCAB, at=-1;
            for (int i=0;i<n-1;i++) {
                NSNumber *rank=ranks[[p subdataWithRange:NSMakeRange(offsets[i],offsets[i+2]-offsets[i])]];
                if (rank && rank.intValue<best) { best=rank.intValue; at=i; }
            }
            if (at<0) break;
            memmove(offsets+at+1,offsets+at+2,(n-at-1)*sizeof(int));
            n--;
        }
        for (int i=0;i<n;i++) {
            NSNumber *rank=ranks[[p subdataWithRange:NSMakeRange(offsets[i],offsets[i+1]-offsets[i])]];
            if (!rank) return 1;
            [tokens addObject:rank];
        }
    }
    return tokens.count>context;
}

typedef int (*Send)(int,const char *,int);
static Send send_bytes;
static BOOL silent;

int gpt_metal_init(const char *path,Send send_fn,int quiet,int capacity) {
    @autoreleasepool {
        context=capacity;
        if (getenv("CFLLM_GPT_SERIAL")) tileWidth=1;
        send_bytes=send_fn;
        silent=quiet;
        return setup(path) || vocabulary();
    }
}

static int emit(int fd,NSDictionary *event,BOOL stream) {
    NSData *data=[NSJSONSerialization dataWithJSONObject:event options:0 error:nil];
    if (!data) return 1;
    return (stream && send_bytes(fd,"data: ",6)) || send_bytes(fd,data.bytes,(int)data.length) ||
        send_bytes(fd,"\n\n",2);
}

static int generate(int fd,NSArray *messages,int limit,BOOL stream,BOOL usage,NSString *effort) {
    double start=NSProcessInfo.processInfo.systemUptime;
    NSMutableArray *tokens=[NSMutableArray array];
    BOOL direct=[effort isEqual:@"none"] || [effort isEqual:@"off"];
    if (effort && !direct) {
        [tokens addObject:@200006];
        if (encode(@"system",tokens)) return 400;
        [tokens addObject:@200008];
        if (encode([@"Reasoning: " stringByAppendingString:effort],tokens)) return 400;
        [tokens addObject:@200007];
    }
    int split=0;
    for (NSUInteger i=0;i<messages.count;i++) {
        id m=messages[i];
        if (![m isKindOfClass:NSDictionary.class] ||
            ![@[@"user",@"assistant",@"system",@"developer"] containsObject:m[@"role"]] ||
            ![m[@"content"] isKindOfClass:NSString.class]) return 400;
        [tokens addObject:@200006];
        NSString *role=m[@"role"];
        if (encode([role isEqual:@"system"] ? @"developer" : role,tokens)) return 400;
        if ([role isEqual:@"assistant"]) {
            [tokens addObject:@200005];
            if (encode(@"final",tokens)) return 400;
        }
        [tokens addObject:@200008];
        if (i && [role isEqual:@"user"]) split=(int)tokens.count;
        if (encode(m[@"content"],tokens)) return 400;
        [tokens addObject:@200007];
    }
    [tokens addObject:@200006];
    if (encode(@"assistant",tokens)) return 400;
    // Explicit low-latency option. Start inside the Harmony final message.
    if (direct) {
        [tokens addObject:@200005];
        if (encode(@"final",tokens)) return 400;
        [tokens addObject:@200008];
    }
    if (tokens.count+limit>context) return 400;
    int pos=(int)tokens.count, cached=0;
    // An exact hit leaves the live KV untouched. If a length-limited
    // request resumes, its last emitted token becomes the next input.
    NSData *prior=cachedOutput && [cachedPrompt isEqualToArray:tokens] ? cachedOutput : nil;
    int replay=MIN(limit,prior.length/sizeof(int));
    int next=0;
    if (replay) {
        cached=pos;
        if (!cachedStop && replay<limit) cachedOutput=nil;
    } else next=prefill(tokens,split,&cached);
    if (next<0) return 500;
    double decode=NSProcessInfo.processInfo.systemUptime;
    NSDictionary *base=@{@"id":[@"chatcmpl-" stringByAppendingString:NSUUID.UUID.UUIDString],
        @"model":@"gpt-oss:20b",@"created":@((long)NSDate.date.timeIntervalSince1970),
        @"object":stream ? @"chat.completion.chunk" : @"chat.completion"};
    NSMutableDictionary *event=[base mutableCopy];
    if (fd>=0 && stream) {
        const char *header="HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/event-stream\r\n\r\n";
        if (send_bytes(fd,header,(int)strlen(header))) return 0;
        event[@"choices"]=@[@{@"index":@0,@"delta":@{@"role":@"assistant"},@"finish_reason":NSNull.null}];
        if (emit(fd,event,YES)) return 0;
    }
    double first=0;
    int generated=0, visible=0, phase=direct ? 3 : 0;
    NSMutableData *text=[NSMutableData data];
    BOOL stopped=NO;
    BOOL decoding=!replay || (!cachedStop && replay<limit);
    // The suffix matcher needs at most 4096 previous positions plus 32 matches.
    int prefix=MIN(pos,4128);
    __attribute__((objc_precise_lifetime)) NSMutableData *storage=decoding && tileWidth>1 ?
        [NSMutableData dataWithLength:(prefix+limit)*sizeof(int)] : nil;
    int *history=storage.mutableBytes;
    if (history) for (int i=0;i<prefix;i++) history[i]=symbols[[tokens[pos-prefix+i] intValue]];
    NSMutableData *completion=history ? [NSMutableData dataWithLength:limit*sizeof(int)] : nil;
    int *output=completion.mutableBytes;
    if (replay) pos+=replay-1;
    int ready[TILE], cursor=0, count=0, proposed=0, accepted=0, cooldown=0;
    while (generated<limit) {
        if (generated<replay) next=((const int *)prior.bytes)[generated];
        if (history) {
            history[prefix+generated]=symbols[next];
            output[generated]=next;
        }
        generated++;
        if (next==200002 || next==199999 || (phase==3 && next==200007)) { stopped=YES; break; }
        // Only publish Harmony's final channel, never analysis or control tokens.
        NSData *p=pieces[next];
        if (next==200005) phase=1;
        else if (phase==1) phase=[p isEqual:[@"final" dataUsingEncoding:NSUTF8StringEncoding]] ? 2 : 0;
        else if (phase==2) phase=next==200008 ? 3 : 0;
        else if (phase==3 && next<199998) {
            if (!visible++) first=NSProcessInfo.processInfo.systemUptime-start;
            [text appendData:p];
            if (stream) {
                NSString *chunk=[[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding];
                if (chunk) {
                    event[@"choices"]=@[@{@"index":@0,@"delta":@{@"content":chunk},@"finish_reason":NSNull.null}];
                    if (emit(fd,event,YES)) return 0;
                    [text setLength:0];
                }
            }
        }
        if (generated==limit) break;
        if (generated<replay) continue;
        if (cursor==count) {
            int input[TILE]={next};
            int room=MIN(tileWidth,limit-generated);
            int guesses=0;
            if (cooldown) cooldown--;
            else if (room>1) guesses=gpt_draft(history,prefix+generated,input+1,room-1);
            for (int j=1;j<=guesses;j++) {
                if (input[j]>=VOCAB && input[j]<VOCAB+1000) input[j]=decimalToken[input[j]-VOCAB];
                if (input[j]<0 || input[j]>=199998) { guesses=j-1; break; }
            }
            count=verify(input,pos,1+guesses,ready);
            if (count<1) return stream ? 0 : 500;
            proposed+=guesses;
            accepted+=count-1;
            if (guesses && count==1) cooldown=8;
            cursor=0;
            pos+=count;
        }
        next=ready[cursor++];
    }
    double end=NSProcessInfo.processInfo.systemUptime;
    if (completion) {
        completion.length=generated*sizeof(int);
        cachedOutput=completion;
        cachedStop=stopped;
    }
    if (!silent && replay) fprintf(stderr,"Metal: %d verified completion tokens replayed\n",replay);
    if (!silent && proposed) fprintf(stderr,"Metal: %d/%d draft tokens accepted\n",accepted,proposed);
    if (!silent && decoding) fprintf(stderr,"Metal: %lu prompt (%d cached) in %.3fs, %d generated, "
        "%.2f decode tok/s, %d visible, %.2f visible tok/s end-to-end, first visible %.3fs\n",
        (unsigned long)tokens.count,cached,decode-start,generated,
        end>decode ? (generated-MAX(1,replay))/(end-decode) : 0,visible,visible/(end-start),first);
    NSString *answer=[[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding] ?: @"";
    if (fd<0) {
        if (!answer.length) { fprintf(stderr,"No final answer within token budget\n"); return 400; }
        puts(answer.UTF8String);
        return 0;
    }
    NSString *finish=stopped ? @"stop" : @"length";
    NSDictionary *counts=@{@"prompt_tokens":@(tokens.count),@"completion_tokens":@(generated),
        @"completion_tokens_details":@{@"cached_tokens":@(replay),
            @"accepted_prediction_tokens":@(accepted),@"rejected_prediction_tokens":@(proposed-accepted)},
        @"prompt_tokens_details":@{@"cached_tokens":@(cached)},
        @"total_tokens":@(tokens.count+generated)};
    if (!stream) {
        const char *header="HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n";
        if (send_bytes(fd,header,(int)strlen(header))) return 0;
        event[@"choices"]=@[@{@"index":@0,@"message":@{@"role":@"assistant",@"content":answer},@"finish_reason":finish}];
        event[@"usage"]=counts;
        emit(fd,event,NO);
    } else {
        event[@"choices"]=@[@{@"index":@0,@"delta":@{},@"finish_reason":finish}];
        if (emit(fd,event,YES)) return 0;
        if (usage) {
            event[@"choices"]=@[];
            event[@"usage"]=counts;
            if (emit(fd,event,YES)) return 0;
        }
        send_bytes(fd,"data: [DONE]\n\n",14);
    }
    return 0;
}

int gpt_metal_chat(int fd,const char *body,int limit) {
    @autoreleasepool {
        if (fd<0) {
            NSString *text=[NSString stringWithUTF8String:body];
            return text ? generate(fd,@[@{@"role":@"user",@"content":text}],limit,NO,NO,nil) : 400;
        }
        NSData *data=[NSData dataWithBytesNoCopy:(void *)body length:strlen(body) freeWhenDone:NO];
        id req=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![req isKindOfClass:NSDictionary.class] || ![req[@"model"] isEqual:@"gpt-oss:20b"] ||
            ![req[@"messages"] isKindOfClass:NSArray.class] || ![req[@"messages"] count] ||
            req[@"tools"] || (req[@"temperature"] && ![req[@"temperature"] isEqual:@0])) return 400;
        id n=req[@"max_completion_tokens"] ?: req[@"max_tokens"] ?: @512;
        id stream=req[@"stream"] ?: @NO;
        id options=req[@"stream_options"] ?: @{};
        if (![n isKindOfClass:NSNumber.class] || [n doubleValue]!=[n intValue] || [n intValue]<1 ||
            [n intValue]>context || ![stream isKindOfClass:NSNumber.class] ||
            ![options isKindOfClass:NSDictionary.class]) return 400;
        id effort=req[@"reasoning_effort"];
        if (effort && ![@[@"low",@"medium",@"high",@"none",@"off"] containsObject:effort]) return 400;
        return generate(fd,req[@"messages"],[n intValue],[stream boolValue],
            [options[@"include_usage"] isEqual:@YES],effort);
    }
}
