// Exercise the decoder's actual KV buffers without a second copy of the GGUF.
#import "../src/models/gptoss-metal.m"

// Consecutive rows deliberately permute the ranks. Expert 0 appears
// four times, 1 three times, 2 twice with a gap, and 3 only once.
static int check_gate_batch(void) {
    const unsigned routes[][4]={{0,1,2,3},{4,0,5,1},{1,6,0,7},{8,2,9,0}};
    memcpy(ids.contents,routes,sizeof(routes));
    for (int i=0;i<TILE*2880;i++) ((float *)norm.contents)[i]=sinf(i*.031f);
    Buffer ref=alloc_buffer(hidden.length);
    Buffer mixed=alloc_buffer(state.length);
    for (int i=0;i<TILE*2880;i++) ((float *)residual.contents)[i]=cosf(i*.073f);
    for (int i=0;i<TILE*4;i++) ((float *)scores.contents)[i]=(i%4+1)*.1f;
    for (int n=2;n<=TILE;n++) {
        memset(hidden.contents,0xff,hidden.length);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        enc=[cmd computeCommandEncoder];
        bind_args(&layers[0].gate,7);
        [enc setBuffer:ref offset:0 atIndex:6];
        grid(gate,GPT_EXPERT_TILES*32,128,n);
        [enc setBuffer:hidden offset:0 atIndex:6];
        grid(gateBatch,GPT_EXPERT_TILES*32,128,n);
        bind_args(&layers[0].down,8);
        [enc setBuffer:mixed offset:0 atIndex:6];
        grid(down,GPT_EXPERT_TILES*32,128,n);
        [enc setBuffer:state offset:0 atIndex:6];
        grid(downBatch,GPT_EXPERT_TILES*32,128,n);
        grid(downReduce,720,128,n);
        [enc endEncoding];
        enc=nil;
        [cmd commit];
        [cmd waitUntilCompleted];
        size_t bytes=n*11520*sizeof(float);
        if (cmd.error || memcmp(ref.contents,hidden.contents,bytes)) return 1;
        if (memcmp(mixed.contents,state.contents,n*GPT_WIDTH*sizeof(float))) return 1;
        for (size_t j=bytes;j<hidden.length;j++)
            if (((unsigned char *)hidden.contents)[j]!=0xff) return 1;
    }
    puts("Paired expert activations and rank-ordered down projections match");
    return 0;
}

// Exercise the real page map, reduction strides and conversion back to
// tokenizer IDs. Re-evaluating the same positions overwrites all live KV.
static int check_shortlist(void) {
    int input[]={90133,173971,52489,55}, full[TILE], reduced[TILE];
    if (shortlist(@[@90133,@173971,@52489,@55])) return 1;
    int rows=vocabRows, *pages=vocabPages.contents;
    for (int p=0;p<rows/128;p++)
        if (pages[p]>=VOCAB/128 || pages[p]<0 || (p && pages[p]<=pages[p-1])) return 1;
    for (NSString *name in @[@"analysis",@"final",@"assistant"]) {
        NSNumber *token=ranks[[name dataUsingEncoding:NSUTF8StringEncoding]];
        if (!token) return 1;
        int found=0;
        for (int i=0;i<rows/128;i++) found|=pages[i]==token.intValue/128;
        if (!found) return 1;
    }
    for (int j=0;j<TILE+1;j++) {
        int id=j<TILE ? input[j] : 200002, found=0;
        for (int i=0;i<rows/128;i++) found|=pages[i]==id/128;
        if (!found) return 1;
    }
    for (int n=1;n<=TILE;n++) {
        vocabRows=VOCAB;
        if (forward(input,0,n,n,full)) return 1;
        NSData *copy=[NSData dataWithBytes:logits.contents length:n*VOCAB*sizeof(float)];
        vocabRows=rows;
        if (forward(input,0,n,n,reduced)) return 1;
        for (int t=0;t<n;t++) {
            const float *ref=(const float *)copy.bytes+t*VOCAB;
            const float *got=(const float *)logits.contents+t*rows;
            int best=0;
            for (int j=0;j<rows;j++) {
                int id=pages[j/128]*128+j%128;
                if (got[j]!=ref[id]) return 1;
                if (ref[id]>ref[best]) best=id;
            }
            if (best!=reduced[t]) return 1;
        }
    }
    vocabRows=VOCAB;
    puts("Shortlisted logits and winners match the selected rows at all batch widths");
    return 0;
}

// Cross a bank boundary with every wide prompt size. Check every state
// and every final logit against the original four-token schedule.
static int check_prefill_widths(int start) {
    int input[PREFILL], next;
    for (int i=0;i<PREFILL;i++) input[i]=42+137*i;
    float reference[PREFILL][GPT_WIDTH];
    local_snapshot(active->promptKV->data,NO,start);
    for (int i=0;i<PREFILL;i+=TILE) {
        if (forward(input+i,start+i,TILE,i+TILE==PREFILL,&next)) return 1;
        memcpy(reference[i],state.contents,TILE*sizeof(reference[0]));
    }
    NSData *expected=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
    for (int n=TILE+1;n<=PREFILL;n++) {
        local_snapshot(active->promptKV->data,YES,start);
        for (int i=0;i<PREFILL;i+=n) {
            int live=MIN(n,PREFILL-i);
            if (forward(input+i,start+i,live,i+live==PREFILL,&next) ||
                memcmp(reference[i],state.contents,live*sizeof(reference[0]))) {
                fprintf(stderr,"Prompt state mismatch at %d with width %d\n",start+i,live);
                return 1;
            }
        }
        if (memcmp(expected.bytes,logits.contents,expected.length)) return 1;
    }
    local_snapshot(active->promptKV->data,YES,start);
    printf("Wide prompt states and logits match at %d\n",start);
    return 0;
}

static int check_tile(int start) {
    int expected[TILE+1], actual[TILE], input[TILE];
    expected[0]=42;
    local_snapshot(active->promptKV->data,NO,start);
    float serial[TILE][GPT_WIDTH];
    for (int i=0;i<TILE;i++) {
        if (forward(expected+i,start+i,1,1,expected+i+1)) return 1;
        memcpy(serial[i],state.contents,sizeof(serial[i]));
    }
    // Prompt prefill projects only the last state. The next verification
    // must reset the shared normalization binding to the first state.
    local_snapshot(active->promptKV->data,YES,start);
    if (forward(expected,start,TILE,1,actual) || actual[0]!=expected[TILE]) return 1;
    for (int n=2;n<=TILE;n++) {
        for (int used=1;used<=n;used++) {
            local_snapshot(active->promptKV->data,YES,start);
            memcpy(input,expected,n*sizeof(int));
            if (used<n) input[used]=(input[used]+1)%VOCAB;
            if (verify(input,start,n,actual)!=used ||
                memcmp(actual,expected+1,used*sizeof(int))) return 1;
            // A future KV row can alter the state without changing the winner.
            if (memcmp(serial,state.contents,used*sizeof(serial[0]))) {
                fprintf(stderr,"State mismatch at position %d, batch %d, accepted %d\n",start,n,used);
                return 1;
            }
            // Recompute the suffix after a rejection, including any wrapped slots.
            for (int j=used;j<TILE;j++) {
                int next;
                if (forward(expected+j,start+j,1,1,&next) || next!=expected[j+1]) return 1;
            }
        }
    }
    printf("Greedy verification and all rejection lengths passed at %d\n",start);
    return 0;
}

// A reply can be partially prepared when another request arrives. Its
// hidden prefix must never affect the next turn, even after an edit.
static int check_prepared(void) {
    int output[]={51,52,53,71,72,73,74,75,76,200002};
    // Interrupt during the answer, finish it, edit the answer, change
    // the next role, or interrupt immediately before the role header.
    const int expectedCached[]={6,12,7,10,8};
    for (int mode=0;mode<5;mode++) {
        int cached;
        active->prompt=nil;
        if (prefill(@[@42,@17],0,&cached)<0 || cached ||
            forward(output,2,3,0,NULL)) return 1;
        active->output=[NSData dataWithBytes:output length:sizeof(output)];
        active->replyStart=3;
        if (!gpt_metal_prepare()) return 1;
        if (mode && !gpt_metal_prepare()) return 1;
        if (mode && mode!=4 && gpt_metal_prepare()) return 1;
        int role=mode==3 ? 99 : userHeader[2];
        NSArray *turn=@[@42,@17,@71,@72,@73,@74,@75,@(mode==2 ? 99 : 76),
                        @200007,@200006,@(role),@200008,@83];
        int next=prefill(turn,0,&cached);
        if (next<0 || cached!=expectedCached[mode]) return 1;
        NSData *expected=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
        active->prompt=nil;
        if (prefill(turn,0,&cached)!=next || cached ||
            memcmp(expected.bytes,logits.contents,expected.length)) return 1;
    }
    active->prompt=nil;
    puts("Partial, complete and edited follow-ups match fresh logits");
    return 0;
}

// Reuse a wrapped system prefix after both the question and a generated
// continuation wrote to the ring. Compare all logits with a fresh prefill.
static int check_prefix(void) {
    enum { split=387 };
    NSMutableArray *tokens=[NSMutableArray array];
    for (int i=0;i<split+5;i++) [tokens addObject:@(20+i%31)];
    int cached,next=prefill(tokens,split,&cached);
    if (next<0 || cached || forward(&next,(int)tokens.count,1,0,NULL)) return 1;
    tokens[split]=@91;
    double start=NSProcessInfo.processInfo.systemUptime;
    int resumed=prefill(tokens,split,&cached);
    double elapsed=NSProcessInfo.processInfo.systemUptime-start;
    if (resumed<0 || cached!=split) return 1;
    NSData *expected=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
    active->prompt=nil;
    NSArray *opening=[tokens subarrayWithRange:NSMakeRange(0,129)];
    int first=prefill(opening,0,&cached);
    if (first<0 || cached) return 1;
    NSData *initial=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
    start=NSProcessInfo.processInfo.systemUptime;
    if (prefill(tokens,split,&cached)!=resumed || cached!=129 ||
        memcmp(expected.bytes,logits.contents,expected.length)) return 1;
    printf("Shared prefix %d/%lu matched logits, reused %.3fs, from opening %.3fs\n",
        split,(unsigned long)tokens.count,elapsed,NSProcessInfo.processInfo.systemUptime-start);
    // The second bank retains the prefix even when the edit precedes the checkpoint.
    tokens[split-1]=@92;
    if (prefill(tokens,0,&cached)<0 || cached!=split-1) return 1;
    tokens[split]=@93;
    if (prefill(tokens,0,&cached)<0 || cached!=split) return 1;
    // Two small rewinds together exceed the ring's spare capacity.
    // The second must fall back to the opening, even though its distance
    // from the latest prompt alone would appear safe.
    if (prefill([tokens subarrayWithRange:NSMakeRange(0,273)],0,&cached)<0 || cached!=272) return 1;
    if (prefill([tokens subarrayWithRange:NSMakeRange(0,201)],0,&cached)<0 || cached!=129) return 1;
    if (prefill(opening,0,&cached)!=first || cached!=128 || active->openingKV->length ||
        memcmp(initial.bytes,logits.contents,initial.length)) return 1;
    // A shorter prompt needs its final token evaluated for the prediction.
    if (prefill([tokens subarrayWithRange:NSMakeRange(0,128)],0,&cached)<0 || cached!=127) return 1;
    return 0;
}

static int check_direct_growth(void) {
    NSArray *first=@[@42,@17,@91], *extended=[first arrayByAddingObject:@36];
    int cached;
    select_request_cache(YES,first,SHORT_CONTEXT-3);
    PromptCache *original=active;
    if (original!=directCache || prefill(first,0,&cached)<0 || cached) return 1;
    select_request_cache(YES,extended,SHORT_CONTEXT-3);
    if (active!=original || active!=chatCache) return 1;
    int next=prefill(extended,0,&cached);
    if (next<0 || cached!=3) return 1;
    NSData *expected=[NSData dataWithBytes:logits.contents length:VOCAB*sizeof(float)];
    select_request_cache(YES,@[@12],1);
    if (active!=directCache || prefill(@[@12],0,&cached)<0 || cached) return 1;
    select_request_cache(YES,extended,1);
    if (active!=original || prefill(extended,0,&cached)!=next || cached!=4) return 1;
    active->prompt=nil;
    if (prefill(extended,0,&cached)!=next || cached ||
        memcmp(expected.bytes,logits.contents,expected.length)) return 1;
    active->prompt=nil;
    puts("Direct prompt growth preserves KV and all logits across the short cache limit");
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        context=2048;
        vocabRows=32768;
        float scoresTest[256]={[9]=1,[174]=1};
        int winnersTest[]={9,174};
        if (gpt_winner(scoresTest,winnersTest,256)!=9) return 1;
        scoresTest[174]=2;
        if (gpt_winner(scoresTest,winnersTest,256)!=174) return 1;
        winnersTest[1]=-1;
        if (gpt_winner(scoresTest,winnersTest,256)!=-1) return 1;
        winnersTest[1]=256;
        if (gpt_winner(scoresTest,winnersTest,256)!=-1) return 1;
        if (argc!=2 || setup(argv[1]) || vocabulary() || check_gate_batch() || check_shortlist()) return 1;
        int pattern[]={20,50,21,50,22,50,23,50}, predicted[3];
        if (gpt_draft(pattern,8,predicted,3)!=3 || predicted[0]!=24 ||
            predicted[1]!=50 || predicted[2]!=25) return 1;
        int copied[]={10,39,41,20,7,9,10,39,41,20};
        int shortCopy[]={10,39,41,20,10,39};
        if (gpt_draft(shortCopy,6,predicted,3)!=1 || predicted[0]!=41) return 1;
        if (gpt_draft(shortCopy,5,predicted,3)!=0) return 1;
        int cost[]={0,20000,-15,0,85}, retry[]={0,0,8,0,24};
        if (draft_width(3,7,cost,retry)!=0 || draft_width(3,8,cost,retry)!=1 ||
            draft_width(3,24,cost,retry)!=3 || draft_width(0,8,cost,retry)!=0) return 1;
        predicted[1]=-1;
        if (gpt_draft(copied,10,predicted,2)!=1 || predicted[0]!=7 || predicted[1]!=-1) return 1;
        int repeated[]={10,39,41,20,7,9,87,52,66,21,80,10,39,41,20,7,9,87,52};
        if (gpt_draft(repeated,18,predicted,3)!=1 || predicted[0]!=52 || predicted[1]!=-1) return 1;
        if (gpt_draft(repeated,19,predicted,3)!=3 || predicted[0]!=66 ||
            predicted[1]!=21 || predicted[2]!=80) return 1;
        if (gpt_draft(repeated,19,predicted,1)!=1 || predicted[0]!=66) return 1;
        int edge[]={INT_MAX-3,INT_MAX-2,INT_MAX-1,INT_MAX};
        if (gpt_draft(edge,4,predicted,3)!=0 || gpt_draft(NULL,0,predicted,3)!=0) return 1;
        if (check_direct_growth() || check_tile(0) || check_prepared()) return 1;
        // A follow-up prompt consumes the previous output except its last
        // token directly from KV. Check against a complete fresh prefill.
        int cached, output[3];
        output[0]=prefill(@[@42,@17],0,&cached);
        if (output[0]<0 || cached || forward(output,2,1,1,output+1) ||
            forward(output+1,3,1,1,output+2)) return 1;
        active->output=[NSData dataWithBytes:output length:sizeof(output)];
        NSArray *extended=@[@42,@17,@(output[0]),@(output[1]),@(output[2]),@83];
        int resumed=prefill(extended,0,&cached);
        if (resumed<0 || cached!=4) return 1;
        active->prompt=nil;
        if (prefill(extended,0,&cached)!=resumed || cached) return 1;
        int prefix[TILE]={17,81,39,103};
        for (int pos=0;pos<127;pos+=TILE)
            if (forward(prefix,pos,MIN(TILE,127-pos),0,NULL)) return 1;
        if (check_prefill_widths(127) || check_tile(127)) return 1;
        // Cross the second bank, then test a full tile that overwrites
        // bank zero. Each row still needs a different tail of bank one.
        for (int pos=127;pos<255;pos+=TILE)
            if (forward(prefix,pos,TILE,0,NULL)) return 1;
        if (check_prefill_widths(255) || check_tile(255) || check_tile(256)) return 1;
        // A batch can cross the global cache's growth boundary in one launch.
        if (forward(prefix,1022,TILE,0,NULL) || active->keys[1].length<1026*512*4) return 1;
        // The last global layer must have written the final value to the
        // replacement buffer, including the row beyond the old allocation.
        if (memcmp((float *)active->values[GPT_LAYERS-1].contents+1025*512,
                   (float *)v.contents+(TILE-1)*512,512*sizeof(float))) return 1;
        active->prompt=nil;
        if (check_prefix()) return 1;
        puts("Chapel drafting and global KV growth passed");
    }
    return 0;
}
