// Opt-in Metal profiling. Retain each layer's real routing and activation
// buffers for inspection after the command completes. No production hooks.
#import "../src/models/gptoss-metal.m"

static int visits[GPT_LAYERS][GPT_EXPERTS], previous[GPT_LAYERS][GPT_EXPERTS];
static long reused, pairs, zerosSeen, small, blocks, smallBlocks;
static int tokensSeen;

static int retain_layers(void) {
    int input[]={90133,173971,52489,55}, next[TILE];
    if (forward(input,0,TILE,TILE,next)) return 1;
    NSData *ref=[NSData dataWithBytes:logits.contents length:logits.length];
    for (int l=0;l<GPT_LAYERS;l++) {
        LayerBindings *b=&layers[l];
        Buffer index=alloc_buffer(ids.length), neurons=alloc_buffer(hidden.length);
        b->route.buf[3]=b->gate.buf[5]=b->down.buf[3]=index;
        b->gate.buf[6]=b->down.buf[2]=neurons;
    }
    if (forward(input,0,TILE,TILE,next) || memcmp(ref.bytes,logits.contents,ref.length)) {
        fprintf(stderr,"Profiling changed the full-vocabulary logits\n");
        return 1;
    }
    return 0;
}

static int sample_layers(int step) {
    tokensSeen++;
    for (int l=0;l<GPT_LAYERS;l++) {
        const unsigned *index=layers[l].route.buf[3].contents;
        const float *values=layers[l].gate.buf[6].contents;
        for (int k=0;k<GPT_TOP;k++) {
            unsigned e=index[k];
            if (e>=GPT_EXPERTS) return 1;
            visits[l][e]++;
            if (step) {
                reused+=previous[l][e]==tokensSeen-1;
                pairs++;
            }
            previous[l][e]=tokensSeen;
        }
        // One scale byte covers 32 values in each MXFP4 down row.
        for (int i=0;i<GPT_WIDTH*GPT_TOP;i+=32) {
            int count=0;
            for (int j=0;j<32;j++) {
                float a=fabsf(values[i+j]);
                if (!isfinite(a)) return 1;
                zerosSeen+=a==0;
                count+=a<1e-3f;
            }
            small+=count;
            smallBlocks+=count==32;
            blocks++;
        }
    }
    return 0;
}

static int descending(const void *a,const void *b) {
    return *(const int *)b-*(const int *)a;
}

// Use the full path's token as the next input for both runs. A missed
// winner must not change the context for the rest of the comparison.
static int profile(const char *label,NSString *request,int rows) {
    NSMutableArray *prompt=[NSMutableArray arrayWithObject:@200006];
    if (encode(@"user",prompt)) return 1;
    [prompt addObject:@200008];
    if (encode(request,prompt)) return 1;
    [prompt addObjectsFromArray:@[@200007,@200006]];
    if (encode(@"assistant",prompt)) return 1;
    [prompt addObject:@200005];
    if (encode(@"final",prompt)) return 1;
    [prompt addObject:@200008];
    vocabRows=rows;
    if (shortlist(prompt)) return 1;
    vocabRows=VOCAB;
    int cached, token=prefill(prompt,0,&cached);
    if (token<0) return 1;
    int steps=0, missed=0, rankMissed=0;
    NSMutableData *text=[NSMutableData data];
    double elapsed[2]={0};
    while (steps<64 && token<199998) {
        [text appendData:pieces[token]];
        int next[2];
        for (int i=0;i<2;i++) {
            int path=(steps+i)%2;
            vocabRows=path ? rows : VOCAB;
            double start=NSProcessInfo.processInfo.systemUptime;
            if (forward(&token,(int)prompt.count+steps,1,1,next+path)) return 1;
            elapsed[path]+=NSProcessInfo.processInfo.systemUptime-start;
        }
        if (sample_layers(steps)) return 1;
        token=next[0];
        // Compare with a fixed merge-rank prefix of the same size, also
        // reserving the tail for control IDs.
        int control=199998/128*128;
        rankMissed+=token>=rows-(VOCAB-control) && token<control;
        missed+=token!=next[1];
        steps++;
    }
    if (!steps || !elapsed[0] || !elapsed[1]) return 1;
    fprintf(stderr,"%s: %.*s\n",label,(int)text.length,(const char *)text.bytes);
    printf("%s,%d,%d,%d,%.2f,%.2f\n",label,steps,rankMissed,missed,
           steps/elapsed[0],steps/elapsed[1]);
    fflush(stdout);
    return 0;
}

// Compare separate processes so the two expert layouts never need to
// reside on the GPU together. The reference belongs to this fixed prompt.
static int expert_stream(const char *model,NSString *path) {
    enum { steps=32, rowBytes=VOCAB*sizeof(float) };
    double start=NSProcessInfo.processInfo.systemUptime;
    context=65536;
    if (setup(model) || vocabulary()) return 1;
    fprintf(stderr,"%s setup %.3f s\n",packedExperts ? "packed" : "mapped",
            NSProcessInfo.processInfo.systemUptime-start);
    NSMutableArray *tokens=[NSMutableArray arrayWithObject:@200006];
    if (encode(@"user",tokens)) return 1;
    [tokens addObject:@200008];
    if (encode(@"Write a function in C that returns the number of bits set in an unsigned integer. Explain the algorithm.",tokens)) return 1;
    [tokens addObjectsFromArray:@[@200007,@200006]];
    if (encode(@"assistant",tokens)) return 1;
    [tokens addObject:@200005];
    if (encode(@"final",tokens)) return 1;
    [tokens addObject:@200008];
    NSMutableData *actual=[NSMutableData dataWithLength:(steps+1)*rowBytes];
    NSData *ref=[NSData dataWithContentsOfFile:path];
    if (!ref && packedExperts) {
        fprintf(stderr,"Run the mapped layout first to create the reference\n");
        return 1;
    }
    puts("layout,trial,prefill_ms,decode_ms_per_token");
    for (int trial=0;trial<=6;trial++) @autoreleasepool {
        cachedPrompt=nil;
        int cached;
        start=NSProcessInfo.processInfo.systemUptime;
        int token=prefill(tokens,0,&cached);
        if (token<0 || cached) return 1;
        double first=NSProcessInfo.processInfo.systemUptime;
        unsigned char *dst=actual.mutableBytes;
        memcpy(dst,logits.contents,rowBytes);
        for (int i=0;i<steps;i++) {
            if (forward(&token,(int)tokens.count+i,1,1,&token)) return 1;
            memcpy(dst+(i+1)*rowBytes,logits.contents,rowBytes);
        }
        double end=NSProcessInfo.processInfo.systemUptime;
        if (!ref) {
            NSError *error=nil;
            if (![actual writeToFile:path options:NSDataWritingWithoutOverwriting error:&error]) {
                NSLog(@"%@",error);
                return 1;
            }
            ref=[actual copy];
        }
        if (![actual isEqualToData:ref]) {
            fprintf(stderr,"Expert layout changed logits in trial %d\n",trial);
            return 1;
        }
        printf("%s,%d,%.3f,%.3f\n",packedExperts?"packed":"mapped",trial,
            (first-start)*1e3,(end-first)*1e3/steps);
        fflush(stdout);
    }
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        if (argc==4 && !strcmp(argv[2],"--expert-stream"))
            return expert_stream(argv[1],@(argv[3]));
        if (argc!=2 && argc!=3) return 1;
        long limit=argc==3 ? strtol(argv[2],NULL,10) : 32768;
        if (limit<4096 || limit>=VOCAB || gpt_metal_init(argv[1],NULL,1,2048,(int)limit)) return 1;
        int rows=vocabRows;
        vocabRows=VOCAB;
        if (retain_layers()) return 1;
        vocabRows=rows;
        if (gpt_metal_warmup()) return 1;
        printf("case,steps,rank_miss,prompt_miss,full_tok_s,short_%d_tok_s\n",rows);
        if (profile("English",@"Explain in 80 words how a CPU cache helps a compiler optimize a loop.",rows) ||
            profile("C",@"Write a C function to reverse an array of floats in place. Show a short example.",rows) ||
            profile("Spanish",@"Explica en 80 palabras cómo funciona la memoria caché de un procesador.",rows) ||
            profile("Chinese",@"请用中文介绍编译器如何优化循环，并给出一个例子。",rows) ||
            profile("Arabic",@"اشرح باللغة العربية كيف تعمل ذاكرة التخزين المؤقت في المعالج مع مثال.",rows))
            return 1;
        int hot=0;
        for (int l=0;l<GPT_LAYERS;l++) {
            qsort(visits[l],GPT_EXPERTS,sizeof(int),descending);
            for (int i=0;i<8;i++) hot+=visits[l][i];
        }
        printf("top 8/32 experts per layer %.2f%%, previous-token overlap %.2f%%\n",
               100.*hot/(tokensSeen*GPT_LAYERS*GPT_TOP),100.*reused/pairs);
        printf("zero activations %.6f%%, abs < 1e-3 %.3f%%, whole 32-value blocks %.6f%%\n",
               100.*zerosSeen/(blocks*32),100.*small/(blocks*32),100.*smallBlocks/blocks);
    }
    return 0;
}
