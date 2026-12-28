#import "../kernels/gptoss-metal.h"

enum { VOCAB=201088 };
static int context;
static GptWeights g;
static Pipeline qkv, linear, winners, rope, attention, merge;
static Buffer partials, state, residual, norm, q, k, v, mix, ids, scores, hidden, zeros, logits, candidates;
static Buffer keys[GPT_LAYERS], values[GPT_LAYERS];
static NSMutableDictionary<NSValue *,id<MTLBuffer>> *buffers;
static id<MTLComputeCommandEncoder> enc;

// Retain a shared page-aligned view per tensor for the lifetime of the model.
static void tensor(const void *p, size_t size, int slot) {
    NSValue *key=[NSValue valueWithPointer:p];
    Buffer buf=buffers[key];
    size_t mask=getpagesize()-1, offset=(uintptr_t)p&mask;
    if (!buf) {
        buf=[gpu newBufferWithBytesNoCopy:(void *)((uintptr_t)p-offset)
            length:(size+offset+mask)&~mask options:MTLResourceStorageModeShared deallocator:nil];
        if (!buf) { fprintf(stderr,"Cannot bind %zu bytes on Metal\n",size); exit(1); }
        buffers[key]=buf;
    }
    [enc setBuffer:buf offset:offset atIndex:slot];
}

static void normalize(Buffer x,const float *w) {
    [enc setBuffer:x offset:0 atIndex:0];
    tensor(w,2880*4,1);
    [enc setBuffer:norm offset:0 atIndex:2];
    dispatch(enc,rms,rms.maxTotalThreadsPerThreadgroup>=1024 ? 1024 : 256);
}

static void matvec(const unsigned short *w, Buffer x, Buffer y, const float *bias, Buffer skip,
                   unsigned rows, unsigned cols) {
    tensor(w,rows*cols*2,0);
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    if (bias) tensor(bias,rows*4,3);
    else [enc setBuffer:zeros offset:0 atIndex:3];
    [enc setBuffer:skip offset:0 atIndex:4];
    [enc setBytes:&cols length:4 atIndex:5];
    launch(enc,linear,rows/4);
}

static void block(int l,unsigned pos) {
    GptAttention *a=&g.attn[l];
    normalize(state,a->norm);
    [enc setBuffer:norm offset:0 atIndex:0];
    [enc setBuffer:zeros offset:0 atIndex:1];
    tensor(a->q,4096*2880*2,2);
    tensor(a->k,512*2880*2,3);
    tensor(a->v,512*2880*2,4);
    tensor(a->qb,4096*4,5);
    tensor(a->kb,512*4,6);
    tensor(a->vb,512*4,7);
    [enc setBuffer:q offset:0 atIndex:8];
    [enc setBuffer:k offset:0 atIndex:9];
    [enc setBuffer:v offset:0 atIndex:10];
    launch(enc,qkv,(4096+512+512)/4);
    bind_buffers(enc,@[q,k,v,keys[l],values[l]]);
    unsigned position[]={pos,l%2 ? pos : pos%128};
    [enc setBytes:position length:8 atIndex:5];
    launch(enc,rope,72);
    unsigned count=l%2 || pos<128 ? pos+1 : 128;
    unsigned chunks=(count+127)/128;
    bind_buffers(enc,@[q,keys[l],values[l]]);
    tensor(a->sinks,64*4,3);
    [enc setBuffer:chunks==1 ? mix : partials offset:0 atIndex:4];
    [enc setBytes:&count length:4 atIndex:5];
    launch(enc,attention,64*chunks*4);
    if (chunks>1) {
        bind_buffers(enc,@[partials,mix]);
        [enc setBytes:&chunks length:4 atIndex:2];
        launch(enc,merge,64);
    }
    matvec(a->out,mix,residual,a->ob,state,2880,4096);

    GptMoe *m=&g.layers[l];
    normalize(residual,m->norm);
    [enc setBuffer:norm offset:0 atIndex:0];
    tensor(m->router,32*2880*4,1);
    tensor(m->router_bias,32*4,2);
    [enc setBuffer:ids offset:0 atIndex:3];
    [enc setBuffer:scores offset:0 atIndex:4];
    dispatch(enc,route,route.maxTotalThreadsPerThreadgroup>=1024 ? 1024 : 256);
    int matrix=GPT_ROW*2880*32;
    tensor(m->gate,matrix,0);
    tensor(m->up,matrix,1);
    tensor(m->gate_bias,2880*32*4,2);
    tensor(m->up_bias,2880*32*4,3);
    [enc setBuffer:norm offset:0 atIndex:4];
    [enc setBuffer:ids offset:0 atIndex:5];
    [enc setBuffer:hidden offset:0 atIndex:6];
    launch(enc,gate,2880*4/2);
    tensor(m->down,matrix,0);
    tensor(m->down_bias,2880*32*4,1);
    [enc setBuffer:hidden offset:0 atIndex:2];
    [enc setBuffer:ids offset:0 atIndex:3];
    [enc setBuffer:scores offset:0 atIndex:4];
    [enc setBuffer:residual offset:0 atIndex:5];
    [enc setBuffer:state offset:0 atIndex:6];
    launch(enc,down,2880/2*4);
}

// Grow global KV only when a request reaches a new high-water mark.
// step() waits for the previous command buffer before the CPU copies KV.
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

static int step(int token,int pos,int predict) {
    @autoreleasepool {
        if (pos>=context || token<0 || token>=VOCAB) return -1;
        reserve_kv(pos);
        uint32_t *dst=state.contents;
        for (int i=0;i<2880;i++) dst[i]=(uint32_t)g.embedding[token*2880+i]<<16;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        enc=[cmd computeCommandEncoder];
        for (int l=0;l<GPT_LAYERS;l++) block(l,pos);
        if (predict) {
            normalize(state,g.norm);
            matvec(g.output,norm,logits,NULL,zeros,VOCAB,2880);
            bind_buffers(enc,@[logits,candidates]);
            launch(enc,winners,VOCAB/128);
        }
        [enc endEncoding];
        enc=nil;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@",cmd.error); return -1; }
        if (!predict) return 0;
        float *s=logits.contents;
        int best=0;
        uint32_t *ids=candidates.contents;
        for (int i=0;i<VOCAB/128;i++) {
            if (ids[i]>=VOCAB) return -1;
            if (s[ids[i]]>s[best]) best=ids[i];
        }
        return isfinite(s[best]) ? best : -1;
    }
}

// The server has one worker. Global layers retain the prefix in place.
// Preserve the local rings before generation overwrites their last 128 slots.
static NSArray<NSNumber *> *cachedPrompt;
static int cachedNext;
static unsigned char localKV[GPT_LAYERS/2][2][128*512*sizeof(float)];

static void local_snapshot(BOOL restore) {
    for (int l=0;l<GPT_LAYERS;l+=2) {
        size_t bytes=sizeof(localKV[0][0]);
        if (restore) {
            memcpy(keys[l].contents,localKV[l/2][0],bytes);
            memcpy(values[l].contents,localKV[l/2][1],bytes);
        } else {
            memcpy(localKV[l/2][0],keys[l].contents,bytes);
            memcpy(localKV[l/2][1],values[l].contents,bytes);
        }
    }
}

static int prefill(NSArray<NSNumber *> *tokens,int *cached) {
    int pos=0, next=cachedNext;
    while (pos<tokens.count && pos<cachedPrompt.count &&
           tokens[pos].intValue==cachedPrompt[pos].intValue) pos++;
    // A long ring cannot rewind. A short one still has every earlier slot.
    if (pos<cachedPrompt.count && cachedPrompt.count>128) pos=0;
    if (pos==tokens.count && pos<cachedPrompt.count) pos--;
    *cached=pos;
    if (pos) local_snapshot(YES);
    if (pos==tokens.count) return next;
    cachedPrompt=nil;
    for (;pos<tokens.count;pos++) {
        next=step(tokens[pos].intValue,pos,pos+1==tokens.count);
        if (next<0) return -1;
    }
    local_snapshot(NO);
    cachedPrompt=[tokens copy];
    cachedNext=next;
    return next;
}

static int setup(const char *path) {
    if (gpt_open(path,&g)) return 1;
    gpu=MTLCreateSystemDefaultDevice();
    if (!gpu) { fprintf(stderr,"Metal unavailable\n"); return 1; }
    queue=[gpu newCommandQueue];
    buffers=[NSMutableDictionary dictionary];
    NSError *error=nil;
    id<MTLLibrary> lib=gpt_library(&error);
    if (!lib) { NSLog(@"%@",error); return 1; }
    gate=pipeline(lib,@"gate_up");
    down=pipeline(lib,@"down_mix");
    rms=pipeline(lib,@"rms");
    route=pipeline(lib,@"route");
    qkv=pipeline(lib,@"qkv");
    linear=pipeline(lib,@"linear");
    winners=pipeline(lib,@"winners");
    candidates=alloc_buffer((VOCAB/128)*4);
    rope=pipeline(lib,@"rope");
    attention=pipeline(lib,@"attention");
    merge=pipeline(lib,@"merge_attention");
    partials=alloc_buffer(((context+127)/128)*64*66*4);
    state=alloc_buffer(2880*4); residual=alloc_buffer(2880*4); norm=alloc_buffer(2880*4);
    q=alloc_buffer(4096*4); k=alloc_buffer(512*4); v=alloc_buffer(512*4); mix=alloc_buffer(4096*4);
    ids=alloc_buffer(16); scores=alloc_buffer(16); hidden=alloc_buffer(4*2880*4);
    logits=alloc_buffer(VOCAB*4); zeros=alloc_buffer(VOCAB*4);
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

static int vocabulary(void) {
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
    for (id m in messages) {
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
    int next=prefill(tokens,&cached);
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
    while (generated<limit) {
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
        next=step(next,pos++,1);
        if (next<0) return stream ? 0 : 500;
    }
    double end=NSProcessInfo.processInfo.systemUptime;
    if (!silent) fprintf(stderr,"Metal: %lu prompt (%d cached) in %.3fs, %d generated, "
        "%.2f decode tok/s, %d visible, %.2f visible tok/s end-to-end, first visible %.3fs\n",
        (unsigned long)tokens.count,cached,decode-start,generated,
        end>decode ? (generated-1)/(end-decode) : 0,visible,visible/(end-start),first);
    NSString *answer=[[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding] ?: @"";
    if (fd<0) {
        if (!answer.length) { fprintf(stderr,"No final answer within token budget\n"); return 400; }
        puts(answer.UTF8String);
        return 0;
    }
    NSString *finish=stopped ? @"stop" : @"length";
    NSDictionary *counts=@{@"prompt_tokens":@(tokens.count),@"completion_tokens":@(generated),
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
