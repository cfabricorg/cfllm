#import "../kernels/gptoss-metal.h"
#include <mach/mach.h>
#include <string.h>
#include <time.h>
#include "../timing.h"
#include "../speculative.h"
#include "../vocab.h"
#include "../guide.h"

#ifndef GPT_TILE
#define GPT_TILE 4
#endif
enum { VOCAB=GPT_VOCAB, TILE=GPT_TILE, LOCAL_SLOTS=256 };
enum { PREFILL=16 };
extern int gpt_winner(const float *,const int *,int);
extern int draft_width(int,int,const int *,const int *);
extern int gpt_draft(const int *,int,int *,int);
static BenchStats *benchmarkStats;
void gpt_metal_benchmark(BenchStats *s) { benchmarkStats=s; }
void gpt_metal_filter(const unsigned char *allowed) { output_allowed=allowed; }
static int vocabRows=VOCAB;
static Buffer vocabPages;
static Pipeline pagedHead[TILE+1];
static NSMutableDictionary<NSData *,NSNumber *> *ranks;

// The final pages include Harmony controls, which must always be scored.
static int shortlist(NSArray<NSNumber *> *tokens) {
    if (vocabRows==VOCAB) return 0;
    int hits[VOCAB/128]={0};
    for (NSNumber *token in tokens) hits[token.intValue/128]++;
    // Harmony spells these with ordinary BPE pieces. Dropping "analysis"
    // can silently turn a reasoning request into a direct answer.
    if (ranks) {
        for (NSString *name in @[@"analysis",@"final",@"assistant",@"commentary"]) {
            NSNumber *token=ranks[[name dataUsingEncoding:NSUTF8StringEncoding]];
            if (token) hits[token.intValue/128]=-1;
        }
    }
    return vocab_select(hits,VOCAB,199998,vocabRows,vocabPages.contents);
}
static int tileWidth=TILE, promptWidth=PREFILL;
static BOOL traceMetal, traceDraft, noDraft;
static int context;
static GptWeights g;
static Pipeline qkvBatch[PREFILL+1], outBatch[PREFILL+1], vocabBatch[TILE+1];
static Pipeline gateBatch;
// Only profiling builds install the split projection pipelines.
static Pipeline qkvBias, outBias;
static Pipeline downBatch, downReduce;
static Pipeline qkv, linear, vocab, winners, rope, merge, windowAttention;
static Buffer partials, state, residual, norm, q, k, v, mix, ids, scores, hidden, zeros, logits, candidates;
// Single worker. Each slot owns its global KV, local ring snapshots,
// completion and replay position. Weights and dispatch scratch are shared.
enum { SHORT_CONTEXT=1024 };
typedef unsigned char LocalKV[GPT_LAYERS/2][2][LOCAL_SLOTS*512*sizeof(float)];
typedef struct {
    LocalKV data;
    int length, written;
} Checkpoint;
typedef struct {
    Buffer keys[GPT_LAYERS], values[GPT_LAYERS];
    Checkpoint snapshots[2], prefixKV;
    Checkpoint *promptKV, *openingKV;
    NSArray<NSNumber *> *prompt;
    NSData *output;
    int next, reasoningLimit, replyStart, prepared;
    BOOL stop;
} PromptCache;

static PromptCache caches[2], *chatCache=&caches[0], *directCache=&caches[1], *active=&caches[0];

static void select_cache(PromptCache *slot) {
    active=slot;
    if (slot->promptKV) return;
    slot->promptKV=&slot->snapshots[0];
    slot->openingKV=&slot->snapshots[1];
    for (int l=0;l<GPT_LAYERS;l++) {
        int slots=l%2 ? MIN(context,SHORT_CONTEXT) : LOCAL_SLOTS;
        slot->keys[l]=alloc_buffer(slots*512*4);
        slot->values[l]=alloc_buffer(slots*512*4);
    }
}

static BOOL extends_prompt(PromptCache *slot,NSArray<NSNumber *> *tokens) {
    NSUInteger n=slot->prompt.count;
    if (!n || n>tokens.count) return NO;
    for (NSUInteger i=0;i<n;i++)
        if (slot->prompt[i].intValue!=tokens[i].intValue) return NO;
    return YES;
}

static void select_request_cache(BOOL direct,NSArray<NSNumber *> *tokens,int limit) {
    if (direct && tokens.count+limit<=SHORT_CONTEXT) {
        // A smaller output budget can bring a promoted chat below the threshold.
        select_cache(!chatCache->reasoningLimit && extends_prompt(chatCache,tokens) ?
                     chatCache : directCache);
        return;
    }
    // Keep an expanding direct conversation in place. Exchange roles only
    // with an unused slot so the small cache never inherits a large KV.
    if (direct && !chatCache->prompt && chatCache->keys[1].length<=SHORT_CONTEXT*512*4 &&
        extends_prompt(directCache,tokens)) {
        PromptCache *unused=chatCache;
        chatCache=directCache;
        directCache=unused;
    }
    select_cache(chatCache);
}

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

// Only retain GGUF views. Scratch and growable KV stay outside the set.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
static id<MTLResidencySet> modelWeights API_AVAILABLE(macos(15.0));
static dispatch_group_t loadingWeights;
static BOOL residencyStarted;
#endif
static double lastCompute;

static Buffer view(const void *p,size_t size,NSUInteger *offset) {
    size_t mask=getpagesize()-1;
    *offset=(uintptr_t)p&mask;
    Buffer b=[gpu newBufferWithBytesNoCopy:(void *)((uintptr_t)p-*offset)
        length:(size+*offset+mask)&~mask options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { fprintf(stderr,"Cannot bind %zu bytes on Metal\n",size); exit(1); }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0,*)) [modelWeights addAllocation:b];
#endif
    return b;
}

static void tensor(Bindings *args,int slot,const void *p,size_t size) {
    args->buf[slot]=view(p,size,&args->offset[slot]);
}

static void bind_args(const Bindings *args,int count) {
    [enc setBuffers:args->buf offsets:args->offset withRange:NSMakeRange(0,count)];
}

static void prepare_bindings(void) {
    Buffer parts=alloc_buffer(hidden.length);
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
        b->down.buf[7]=parts;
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
    return batch>=2 && !((uintptr_t)w & 7);
}

// Each full four-row grid can work on a separate block of four inputs.
static int projectionLimit=PREFILL/4;
static BOOL variable_rows(int batch) {
    return batch>TILE && batch!=8 && batch!=PREFILL;
}

static int projection_blocks(int batch) {
    return MIN(projectionLimit,(batch+3)/4);
}

static void project_output(int l,int batch) {
    unsigned cols=4096;
    bind_args(&layers[l].out,5);
    if (matrix_tile(batch,g.attn[l].out)) {
        grid(outBatch[batch],2880*8,128,projection_blocks(batch));
        if (outBias) grid(outBias,2880,128,batch);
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
    if (matrix_tile(batch,a->q) && matrix_tile(batch,a->k) && matrix_tile(batch,a->v)) {
        grid(qkvBatch[batch],5120*8,128,projection_blocks(batch));
        if (qkvBias) grid(qkvBias,5120,128,batch);
    } else grid(qkv,5120*8,128,batch);
    // Two banks keep the previous window readable while the tile writes
    // new KV. Split at bank boundaries to keep the RoPE stores contiguous.
    for (int t=0;t<batch;) {
        BOOL wrapped=!(l%2) && pos>=128;
        unsigned count=pos+1;
        unsigned chunks=wrapped ? 1 : (count+127)/128;
        int rows=MIN(batch-t,128-(int)(pos%128));
        if (chunks>1) rows=MIN(rows,(int)(partials.length/(chunks*64*66*4)));
        [enc setBuffer:q offset:t*4096*4 atIndex:0];
        [enc setBuffer:k offset:t*512*4 atIndex:1];
        [enc setBuffer:v offset:t*512*4 atIndex:2];
        [enc setBuffer:active->keys[l] offset:0 atIndex:3];
        [enc setBuffer:active->values[l] offset:0 atIndex:4];
        unsigned position[]={pos,l%2 ? pos : pos%LOCAL_SLOTS};
        [enc setBytes:position length:8 atIndex:5];
        grid(rope,72*32,128,rows);
        // The rotated query remains bound at slot zero.
        [enc setBuffer:active->keys[l] offset:0 atIndex:1];
        [enc setBuffer:active->values[l] offset:0 atIndex:2];
        [enc setBuffer:b->sinks offset:b->sinksOffset atIndex:3];
        [enc setBuffer:chunks==1 ? mix : partials offset:chunks==1 ? t*4096*4 : 0 atIndex:4];
        [enc setBytes:&count length:4 atIndex:5];
        if (wrapped) grid(windowAttention,64*128,128,rows);
        else dispatch_attention(enc,chunks,rows);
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
    grid(batch>1 ? gateBatch : gate,GPT_EXPERT_TILES*32,128,batch);
    if (batch>=4 && downBatch) {
        bind_args(&b->down,8);
        grid(downBatch,GPT_EXPERT_TILES*32,128,batch);
        grid(downReduce,720,128,batch);
    } else {
        bind_args(&b->down,7);
        grid(down,GPT_EXPERT_TILES*32,128,batch);
    }
}

// Grow global KV only when a request reaches a new high-water mark.
// forward() waits for the previous command buffer before the CPU copies KV.
static void reserve_kv(int pos) {
    size_t bytes=active->keys[1].length;
    if ((pos+1)*512*sizeof(float)<=bytes) return;
    size_t size=MIN(context*512*sizeof(float),bytes*2);
    for (int l=1;l<GPT_LAYERS;l+=2) {
        Buffer nextKeys=alloc_buffer(size), nextValues=alloc_buffer(size);
        memcpy(nextKeys.contents,active->keys[l].contents,bytes);
        memcpy(nextValues.contents,active->values[l].contents,bytes);
        active->keys[l]=nextKeys;
        active->values[l]=nextValues;
    }
}

// Diagnostic only. Sample system-wide VM counters without logging any
// token IDs, prompts or replies. A missing sample has zero wired pages.
static void trace_batch(id<MTLCommandBuffer> cmd,int pos,int batch,int predict,
        double start,double submit,double committed) {
    static double previous;
    static mach_port_t host;
    double begin=cmd.GPUStartTime, end=cmd.GPUEndTime;
    double done=NSProcessInfo.processInfo.systemUptime;
    if (!host) host=mach_host_self();
    vm_statistics64_data_t vm={0};
    mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    host_statistics64(host,HOST_VM_INFO64,(host_info64_t)&vm,&count);
    fprintf(stderr,"Metal batch pos=%d rows=%d predictions=%d gap_us=%.0f encode_us=%.0f "
        "commit_us=%.0f queue_us=%.0f gpu_us=%.0f wake_us=%.0f select_us=%.0f total_us=%.0f "
        "wired_mib=%llu pageins=%llu swapins=%llu swapouts=%llu\n",
        pos,batch,predict,previous ? (start-previous)*1e6 : 0,(submit-start)*1e6,
        (committed-submit)*1e6,(begin-submit)*1e6,(end-begin)*1e6,(lastCompute-end)*1e6,
        (done-lastCompute)*1e6,(done-start)*1e6,(uint64_t)vm.wire_count*getpagesize()>>20,
        vm.pageins,vm.swapins,vm.swapouts);
    previous=done;
}

// Predict either the final prompt row, every verification row, or none.
static int forward(const int *tokens,int pos,int batch,int predict,int *out) {
    @autoreleasepool {
        if (pos<0 || batch<1 || batch>PREFILL ||
            predict<0 || predict>MIN(batch,TILE) || pos+batch>context) return 1;
        double start=traceMetal ? NSProcessInfo.processInfo.systemUptime : 0;
        reserve_kv(pos+batch-1);
        uint32_t *dst=state.contents;
        for (int t=0;t<batch;t++) {
            int token=tokens[t];
            if (token<0 || token>=VOCAB) return 1;
            for (int i=0;i<2880;i++) dst[t*2880+i]=(uint32_t)g.embedding[token*2880+i]<<16;
        }
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        enc=[cmd computeCommandEncoder];
        // Slots 0–10 change per layer. Bind the tail length once for both projections.
        if (variable_rows(batch)) [enc setBytes:&batch length:sizeof(batch) atIndex:11];
        for (int l=0;l<GPT_LAYERS;l++) block(l,pos,batch);
        if (predict) {
            finalRms.offset[0]=(batch-predict)*2880*4;
            bind_args(&finalRms,3);
            single_group(rms,predict);
            bind_args(&head,3);
            if (vocabRows!=VOCAB) {
                [enc setBuffer:vocabPages offset:0 atIndex:3];
                launch(enc,pagedHead[predict],vocabRows/4);
            } else if (matrix_tile(predict,g.output)) launch(enc,vocabBatch[predict],VOCAB/4);
            else grid(vocab,VOCAB*8,128,predict);
            bind_args(&winnersArgs,2);
            grid(winners,vocabRows/4,128,predict);
        }
        [enc endEncoding];
        enc=nil;
        double submit=traceMetal ? NSProcessInfo.processInfo.systemUptime : 0;
        [cmd commit];
        double committed=traceMetal ? NSProcessInfo.processInfo.systemUptime : 0;
        [cmd waitUntilCompleted];
        if (!cmd || cmd.error) { NSLog(@"%@",cmd.error); return 1; }
        lastCompute=NSProcessInfo.processInfo.systemUptime;
        for (int t=0;t<predict;t++) {
            float *s=(float *)logits.contents+t*vocabRows;
            int *bestIds=(int *)candidates.contents+t*(vocabRows/128);
            int best=0;
            if (output_allowed) {
                best=-1;
                for (int i=0;i<vocabRows;i++)
                    if (output_allowed[i] && (best<0 || s[i]>s[best])) best=i;
            } else best=gpt_winner(s,bestIds,vocabRows);
            if (best<0 || !isfinite(s[best])) return 1;
            out[t]=vocabRows==VOCAB ? best : vocab_token(vocabPages.contents,best);
        }
        if (traceMetal) trace_batch(cmd,pos,batch,predict,start,submit,committed);
        return 0;
    }
}

// A rejected row is ahead of the accepted position. The local ring has
// room for the entire live window plus every speculative write.
static int verify(const int *input,int pos,int count,int *output) {
    if (forward(input,pos,count,count,output)) return -1;
    // The drafter excludes control tokens so every stop is a mismatch.
    return count==1 ? 1 : cf_verified_rows(input+1,output,count,-1,-1);
}

static int userHeader[]={200007,200006,-1,200008};
// Close analysis and open a fresh assistant final message. Resolve the
// ordinary BPE pieces from the loaded tokenizer, never from client text.
static int finalTransition[]={200007,200006,-1,200005,-1,200008};
enum { TRANSITION_COUNT=sizeof(finalTransition)/sizeof(finalTransition[0]) };
static void local_snapshot(LocalKV localKV,BOOL restore,int positions) {
    size_t bytes=MIN(positions,LOCAL_SLOTS)*512*sizeof(float);
    for (int l=0;l<GPT_LAYERS;l+=2) {
        if (restore) {
            memcpy(active->keys[l].contents,localKV[l/2][0],bytes);
            memcpy(active->values[l].contents,localKV[l/2][1],bytes);
        } else {
            memcpy(localKV[l/2][0],active->keys[l].contents,bytes);
            memcpy(localKV[l/2][1],active->values[l].contents,bytes);
        }
    }
}

static void save_checkpoint(Checkpoint *cp,int pos,int written) {
    local_snapshot(cp->data,NO,pos);
    cp->length=pos;
    cp->written=MAX(pos,written);
}

// Rewinding a wrapped ring does not restore overwritten slots. Carry
// the furthest write through subsequent edits and rejected drafts.
static BOOL can_resume(int written,int pos) {
    return written<=LOCAL_SLOTS || written-pos<=LOCAL_SLOTS-128;
}

static int reusable(const Checkpoint *cp,int match) {
    int pos=MIN(cp->length,match);
    return can_resume(cp->written,pos) ? pos : 0;
}

// A chat client sends back just the final answer. Its KV must be computed
// without the intervening private analysis. Reuse the token IDs in place
// and leave the original prompt snapshot and replay buffer intact.
int gpt_metal_prepare(void) {
    // A short direct request may have interrupted chat preparation.
    active=chatCache;
    if (!active->replyStart || !active->output) return 0;
    int length=(int)(active->output.length/sizeof(int))-1-active->replyStart;
    int pos=(int)active->prompt.count+active->prepared;
    int end=length;
    if (userHeader[2]>=0 && (int)active->prompt.count+length+4<context) end+=4;
    if (active->prepared>=end) return 0;
    if (!active->prepared) local_snapshot(active->promptKV->data,YES,(int)active->prompt.count);
    const int *reply=(const int *)active->output.bytes+active->replyStart;
    // The usual next turn starts with end, start, user, message. Prepare
    // that tile separately so we can use both input buffers in place.
    const int *input=active->prepared<length ? reply+active->prepared : userHeader+(active->prepared-length);
    int n=MIN(tileWidth,(active->prepared<length ? length : end)-active->prepared);
    if (forward(input,pos,n,0,NULL)) {
        // The live ring is no longer trustworthy. Fall back to the snapshot.
        active->output=nil;
        active->replyStart=active->prepared=0;
        return 0;
    }
    active->prepared+=n;
    return active->prepared<end;
}

static int prefill_mode(NSArray<NSNumber *> *tokens,int split,int *cached,BOOL rescore) {
    int pos=0, next=active->next;
    while (pos<tokens.count && pos<active->prompt.count &&
           tokens[pos].intValue==active->prompt[pos].intValue) pos++;
    // Only the exact prompt has a saved prediction. Shorter requests
    // must evaluate their final token even if every input ID matched.
    if (pos==tokens.count && (rescore || pos<active->prompt.count)) pos--;
    // A new conversation can share its system instructions and first
    // question even after both recent rings have wrapped.
    Checkpoint *snapshot=active->promptKV;
    if (pos && !can_resume(active->promptKV->written,pos)) {
        int recent=reusable(&active->prefixKV,pos), opening=reusable(active->openingKV,pos);
        snapshot=recent>=opening ? &active->prefixKV : active->openingKV;
        pos=MAX(recent,opening);
    }
    int written=pos ? snapshot->written : 0;
    // The live ring holds either the original decode or as much of the
    // visible reply as fit in the idle interval. Require an exact match.
    int matched=0;
    if (active->output && pos==active->prompt.count && pos<tokens.count) {
        int length=(int)(active->output.length/sizeof(int))-1;
        int live=active->prepared ? active->prepared : length;
        const int *prior=active->output.bytes;
        if (active->prepared) { prior+=active->replyStart; length-=active->replyStart; }
        int bound=MIN(live,(int)tokens.count-pos-1);
        while (matched<bound) {
            int id=matched<length ? prior[matched] : userHeader[matched-length];
            if (id!=tokens[pos+matched].intValue) break;
            matched++;
        }
        int high=MAX(written,pos+live+(active->prepared ? 0 : tileWidth-1));
        if (matched && can_resume(high,pos+matched)) written=high;
        else matched=0;
    }
    if (matched) pos+=matched;
    else if (pos) local_snapshot(snapshot->data,YES,pos);
    *cached=pos;
    if (pos==tokens.count) return next;
    if (active->openingKV->length>pos) active->openingKV->length=0;
    if (!active->openingKV->length && active->prompt.count && pos>=active->prompt.count) {
        // Keep the first prompt by swapping buffers, without copying KV.
        Checkpoint *spare=active->openingKV;
        active->openingKV=active->promptKV;
        active->promptKV=spare;
    }
    active->prompt=nil;
    active->output=nil;
    active->replyStart=active->prepared=0;
    // Keep one extra ring before the last question. For a single long
    // message, checkpoint the start of its final 128-token chunk.
    if (tokens.count<=128) split=0;
    else if (!split) split=((int)tokens.count-1)/128*128;
    if (active->prefixKV.length>pos || !split) active->prefixKV.length=0;
    while (pos<tokens.count) {
        if (split && split<=pos) {
            if (active->prefixKV.length!=split) save_checkpoint(&active->prefixKV,pos,written);
            split=0;
        }
        // Wider tiles only consume known prompt tokens. Keep speculative
        // writes and vocabulary projection bounded by TILE.
        int input[PREFILL], left=(split ? split : (int)tokens.count)-pos;
        int n=tileWidth==1 ? 1 : MIN(promptWidth,left);
        for (int i=0;i<n;i++) input[i]=tokens[pos+i].intValue;
        if (forward(input,pos,n,pos+n==tokens.count,&next)) return -1;
        pos+=n;
    }
    save_checkpoint(active->promptKV,pos,written);
    active->prompt=[tokens copy];
    active->next=next;
    return next;
}

static int prefill(NSArray<NSNumber *> *tokens,int split,int *cached) {
    return prefill_mode(tokens,split,cached,NO);
}


static void trace_load(const char *stage) {
    if (!traceMetal) return;
    static double previous;
    double now=NSProcessInfo.processInfo.systemUptime;
    if (previous) fprintf(stderr,"Metal load %s %.3fs\n",stage,now-previous);
    previous=now;
}

static int setup(const char *path) {
    trace_load("start");
    if (metal_session() || gpt_open(path,&g)) return 1;
    gpu=MTLCreateSystemDefaultDevice();
    if (!gpu) { fprintf(stderr,"Metal unavailable\n"); return 1; }
    queue=[gpu newCommandQueue];
    trace_load("device and mapping");
    NSError *error=nil;
    id<MTLLibrary> lib=gpt_library(&error);
    if (!lib) { NSLog(@"%@",error); return 1; }
    trace_load("shader library");
    gate=pipeline(lib,@"gate_up");
    gateBatch=pipeline(lib,@"gate_batch");
    down=pipeline(lib,@"down_mix");
    downBatch=pipeline(lib,@"down_batch");
    downReduce=pipeline(lib,@"down_reduce");
    rms=pipeline(lib,@"rms");
    route=pipeline(lib,@"route");
    qkv=pipeline(lib,@"qkv");
    for (unsigned b=1;b<=PREFILL;b++) {
        if (variable_rows(b)) {
            qkvBatch[b]=qkvBatch[1];
            outBatch[b]=outBatch[1];
            continue;
        }
        qkvBatch[b]=make_pipeline(lib,@"qkv_batch",b);
        outBatch[b]=make_pipeline(lib,@"out_batch",b);
        if (b>=2 && b<=TILE) vocabBatch[b]=make_pipeline(lib,@"vocab_batch",b);
    }
    vocab=pipeline(lib,@"vocab");
    if (vocabRows!=VOCAB) {
        if ((uintptr_t)g.output & 7) return 1;
        vocabPages=alloc_buffer((VOCAB/128)*sizeof(int));
        for (int b=1;b<=TILE;b++) pagedHead[b]=make_pipeline(lib,@"vocab_pages",b);
        if (shortlist(nil)) return 1;
    }
    linear=pipeline(lib,@"linear");
    winners=pipeline(lib,@"winners");
    candidates=alloc_buffer(TILE*(VOCAB/128)*4);
    rope=pipeline(lib,@"rope");
    prepare_attention(lib);
    windowAttention=pipeline(lib,@"window_attention");
    merge=pipeline(lib,@"merge_attention");
    trace_load("pipelines");
    partials=alloc_buffer(((context+127)/128)*64*66*4);
    state=alloc_buffer(PREFILL*2880*4); residual=alloc_buffer(PREFILL*2880*4); norm=alloc_buffer(PREFILL*2880*4);
    q=alloc_buffer(PREFILL*4096*4); k=alloc_buffer(PREFILL*512*4); v=alloc_buffer(PREFILL*512*4); mix=alloc_buffer(PREFILL*4096*4);
    ids=alloc_buffer(PREFILL*16); scores=alloc_buffer(PREFILL*16); hidden=alloc_buffer(PREFILL*4*2880*4);
    logits=alloc_buffer(TILE*VOCAB*4); zeros=alloc_buffer(4096*4);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0,*)) {
        if (g.size<=gpu.recommendedMaxWorkingSetSize)
            modelWeights=[gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    }
#endif
    prepare_bindings();
    trace_load("bindings");
    select_cache(chatCache);
    return 0;
}

static NSMutableArray<NSData *> *pieces;
static NSRegularExpression *split;

// Token IDs follow merge frequency. Give canonical decimal pieces an
// ordered representation for the draft predictor, never for the model.
static int symbols[VOCAB], decimalToken[1000];

// Short BPE pieces have many equal lengths and shared prefixes. Hash
// every byte and let CFData equality resolve collisions.
static CFHashCode piece_hash(const void *key) {
    CFDataRef piece=key;
    const UInt8 *bytes=CFDataGetBytePtr(piece);
    CFIndex length=CFDataGetLength(piece);
    uint32_t hash=2166136261u;
    for (CFIndex i=0;i<length;i++) hash=(hash^bytes[i])*16777619u;
    return hash;
}

static int vocabulary(void) {
    for (int i=0;i<1000;i++) decimalToken[i]=-1;
    int decode[324];
    for (int i=0;i<324;i++) decode[i]=-1;
    int extra=256;
    for (int i=0;i<256;i++) {
        int direct=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
        decode[direct ? i : extra++]=i;
    }
    CFDictionaryKeyCallBacks keys=kCFTypeDictionaryKeyCallBacks;
    keys.hash=piece_hash;
    ranks=CFBridgingRelease(CFDictionaryCreateMutable(NULL,0,&keys,&kCFTypeDictionaryValueCallBacks));
    pieces=[NSMutableArray arrayWithCapacity:VOCAB];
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
    NSNumber *user=ranks[[@"user" dataUsingEncoding:NSUTF8StringEncoding]];
    userHeader[2]=user ? user.intValue : -1;
    NSNumber *assistant=ranks[[@"assistant" dataUsingEncoding:NSUTF8StringEncoding]];
    NSNumber *final=ranks[[@"final" dataUsingEncoding:NSUTF8StringEncoding]];
    if (!assistant || !final) return 1;
    finalTransition[2]=assistant.intValue;
    finalTransition[4]=final.intValue;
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

int gpt_metal_init(const char *path,Send send_fn,int quiet,int capacity,int budget) {
    @autoreleasepool {
        context=capacity;
        vocabRows=vocab_budget(budget,VOCAB);
        if (!vocabRows) return 1;
        if (getenv("CFLLM_GPT_SERIAL")) tileWidth=1;
        traceMetal=getenv("CFLLM_METAL_TRACE")!=NULL;
        // This Metal plugin is also built independently of the gateway.
        const char *disable=getenv("CFLLM_NO_DRAFT"),*trace=getenv("CFLLM_DRAFT_TRACE");
        noDraft=getenv("CFLLM_GPT_NO_DRAFT")!=NULL || (disable && !strcmp(disable,"1"));
        traceDraft=trace && !strcmp(trace,"1");
        send_bytes=send_fn;
        silent=quiet;
        if (setup(path)) return 1;
        int bad=vocabulary() || shortlist(nil);
        trace_load("tokenizer");
        return bad;
    }
}

// Refresh the residency hint without submitting any GPU work. Older
// systems and devices without enough budget use the usual demand paging.
int gpt_metal_keep_warm(int idleSeconds) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0,*)) {
        if (!modelWeights) return 0;
        // A terminal can sit at its first prompt for several seconds.
        // Overlap page-in with typing. The first GPU command can also
        // fault in weights normally if input is already available.
        if (!residencyStarted) {
            residencyStarted=YES;
            if (!lastCompute) lastCompute=NSProcessInfo.processInfo.systemUptime;
            loadingWeights=dispatch_group_create();
            dispatch_group_async(loadingWeights,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                [modelWeights commit];
                [modelWeights requestResidency];
            });
        }
        if (loadingWeights && dispatch_group_wait(loadingWeights,DISPATCH_TIME_NOW)) return 1;
        loadingWeights=nil;
        if (lastCompute) {
            // Health checks and completion replay must not renew the timeout.
            if (NSProcessInfo.processInfo.systemUptime-lastCompute>=idleSeconds) {
                [modelWeights endResidency];
                lastCompute=0;
                return 0;
            }
            [modelWeights requestResidency];
            return 1;
        }
    }
#endif
    return 0;
}

// Exercise the real prefill and decode paths before listen(). No chat
// cache is published. The first request writes KV from position zero.
int gpt_metal_warmup(void) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0,*)) {
        [modelWeights commit];
        residencyStarted=YES;
    }
#endif
    int input[TILE]={42,17,81,39}, output[TILE];
    int width=MIN(tileWidth,context);
    if (width>1 && forward(input,0,width,width,output)) return 1;
    return forward(input,0,1,1,output);
}

static int emit(int fd,NSDictionary *event,BOOL stream) {
    NSData *data=[NSJSONSerialization dataWithJSONObject:event options:0 error:nil];
    if (!data) return 1;
    return (stream && send_bytes(fd,"data: ",6)) || send_bytes(fd,data.bytes,(int)data.length) ||
        send_bytes(fd,"\n\n",2);
}

// A UTF-8 character may span token boundaries. Keep pending bytes per channel.
static int stream_piece(int fd,NSMutableDictionary *event,NSString *field,NSMutableData *pending,NSData *piece) {
    [pending appendData:piece];
    NSString *chunk=[[NSString alloc] initWithData:pending encoding:NSUTF8StringEncoding];
    if (!chunk) return 0;
    event[@"choices"]=@[@{@"index":@0,@"delta":@{field:chunk},@"finish_reason":NSNull.null}];
    [pending setLength:0];
    return emit(fd,event,YES);
}

static NSString *defaultEffort;
static int defaultReasoningLimit=-1;

int gpt_metal_reasoning(const char *level,int cap) {
    if (cap < -1 || cap>context) return 1;
    defaultEffort=*level ? [NSString stringWithUTF8String:level] : nil;
    defaultReasoningLimit=cap;
    return 0;
}

static const char *metal_piece(void *unused,int row,size_t *len) {
    int token=vocabRows==VOCAB ? row : vocab_token(vocabPages.contents,row);
    if (token>=199998) return NULL;
    NSData *p=pieces[token];
    *len=p.length;
    return p.bytes;
}

static int sample_metal(Sampling *sampling,unsigned *rng) {
    int row=sample_row(sampling,rng,logits.contents,vocabRows,metal_piece,NULL);
    return row<0 || vocabRows==VOCAB ? row : vocab_token(vocabPages.contents,row);
}

static int generate(int fd,NSArray *messages,int limit,BOOL stream,BOOL usage,NSString *effort,
        int reasoningLimit,Sampling *sampling,int *decisionTokens,char **reply) {
    Guide *guide=sampling ? sampling->guide : NULL;
    BOOL custom=guide || (sampling && sampling->temperature>0 && sampling->top_k!=1);
    unsigned rng=custom && sampling->seed<0 ? arc4random() : sampling ? sampling->seed : 0;
    // Give automatic tool selection a private planning phase. Only the
    // final channel is subject to the JSON grammar.
    BOOL plan=guide_auto_tools(guide) && (!limit || limit>=64);
    if (guide && !plan) reasoningLimit=0;
    if (plan && !effort) effort=@"low";
    double start=NSProcessInfo.processInfo.systemUptime;
    NSMutableArray *tokens=[NSMutableArray array];
    BOOL direct=!reasoningLimit || [effort isEqual:@"none"] || [effort isEqual:@"off"];
    if (direct) reasoningLimit=0;
    plan=plan && !direct;
    if (effort && !direct) {
        [tokens addObject:@200006];
        if (encode(@"system",tokens)) return 400;
        [tokens addObject:@200008];
        time_t now=time(NULL);
        struct tm today;
        char date[11];
        if (!localtime_r(&now,&today) || !strftime(date,sizeof(date),"%Y-%m-%d",&today)) return 500;
        NSString *system=[NSString stringWithFormat:
            @"You are ChatGPT, a large language model trained by OpenAI.\n"
            @"Knowledge cutoff: 2024-06\nCurrent date: %s\n\nReasoning: %@\n\n"
            @"# Valid channels: analysis, commentary, final. Channel must be included for every message.",date,effort];
        if (encode(system,tokens)) return 400;
        [tokens addObject:@200007];
    }
    int split=0, included=0;
    for (id m in messages) {
        if (![m isKindOfClass:NSDictionary.class]) return 400;
        NSString *role=m[@"role"];
        // A length-limited turn can finish before any text reaches the client.
        // Calls with null content were already rendered by the tool template.
        if ([role isEqual:@"assistant"] && m[@"content"]==NSNull.null && !m[@"tool_calls"]) continue;
        if (![@[@"user",@"assistant",@"system",@"developer"] containsObject:role] ||
            ![m[@"content"] isKindOfClass:NSString.class]) return 400;
        [tokens addObject:@200006];
        if (encode([role isEqual:@"system"] ? @"developer" : role,tokens)) return 400;
        if ([role isEqual:@"assistant"]) {
            [tokens addObject:@200005];
            if (encode(@"final",tokens)) return 400;
        }
        [tokens addObject:@200008];
        if (included && [role isEqual:@"user"]) split=(int)tokens.count;
        included++;
        NSString *content=m[@"content"];
        if (effort && !direct && [role isEqual:@"system"])
            content=[@"\n\n# Instructions\n\n" stringByAppendingString:content];
        if (encode(content,tokens)) return 400;
        [tokens addObject:@200007];
    }
    if (!included) return 400;
    [tokens addObject:@200006];
    if (encode(@"assistant",tokens)) return 400;
    if (direct || plan) {
        [tokens addObject:@200005];
        if (encode(plan ? @"analysis" : @"final",tokens)) return 400;
        [tokens addObject:@200008];
    }
    if (!limit && fd>=0) {
        // Reasoning and the final reply share one budget. A long analysis
        // can consume the whole 512-token default before any text is sent.
        if (tokens.count>=context) return 400;
        limit=MIN(effort && !direct ? 1536 : 512,context-(int)tokens.count);
    }
    if (reply && tokens.count<context) limit=MIN(limit,context-(int)tokens.count);
    if (limit<1 || tokens.count+limit>context) return 400;
    Sampling planning={0};
    if (plan) {
        planning=*sampling;
        planning.guide=NULL;
        int cap=reasoningLimit>=0 ? reasoningLimit :
            [effort isEqual:@"high"] ? 512 : [effort isEqual:@"medium"] ? 256 : 128;
        reasoningLimit=MIN(cap,MAX(1,limit/3));
    }
    if (shortlist(tokens)) return 500;
    // Keep short direct requests (e.g. effort selection) from evicting
    // the conversation. Longer requests always use the growable slot.
    select_request_cache(direct,tokens,limit);
    int pos=(int)tokens.count, cached=0;
    // An exact hit leaves the live KV untouched. If a length-limited
    // request resumes, its last emitted token becomes the next input.
    // A changed reasoning cap can change the continuation even when the
    // prompt is identical. Restore prompt KV and drop the stale response.
    // Recompute the final prompt logit row for sampling. A cached argmax
    // cannot reconstruct a distribution or a constrained prediction.
    if (custom) active->output=nil;
    BOOL same=active->output && [active->prompt isEqualToArray:tokens];
    if (same && active->reasoningLimit!=reasoningLimit) {
        active->output=nil;
        active->replyStart=active->prepared=0;
    }
    NSData *prior=same ? active->output : nil;
    int replay=MIN(limit,prior.length/sizeof(int));
    int next=0;
    if (replay) {
        cached=pos;
        if (!active->stop && replay<limit) active->output=nil;
    } else if (custom) {
        next=prefill_mode(tokens,split,&cached,YES);
        if (next>=0 && (!plan || planning.temperature>0)) next=sample_metal(plan ? &planning : sampling,&rng);
    } else next=prefill(tokens,split,&cached);
    if (next<0) return 500;
    if (decisionTokens) { *decisionTokens=pos; return 0; }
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
    enum { OTHER, CHANNEL, FINAL_HEADER, FINAL_TEXT, ANALYSIS_HEADER, ANALYSIS_TEXT };
    int generated=0, visible=0, reasoning=0, finalHeader=0;
    int transitionAt=-1, forced=0;
    int phase=direct ? FINAL_TEXT : plan ? ANALYSIS_TEXT : OTHER;
    NSMutableData *text=[NSMutableData data];
    NSMutableData *analysis=stream ? [NSMutableData data] : nil;
    BOOL stopped=NO;
    BOOL decoding=!replay || (!active->stop && replay<limit);
    // The suffix matcher needs at most 4096 previous positions plus 32 matches.
    int prefix=MIN(pos,4128);
    __attribute__((objc_precise_lifetime)) NSMutableData *storage=!custom && decoding && tileWidth>1 ?
        [NSMutableData dataWithLength:(prefix+limit)*sizeof(int)] : nil;
    int *history=storage.mutableBytes;
    if (history) for (int i=0;i<prefix;i++) history[i]=symbols[[tokens[pos-prefix+i] intValue]];
    NSMutableData *completion=history ? [NSMutableData dataWithLength:limit*sizeof(int)] : nil;
    int *output=completion.mutableBytes;
    if (replay) pos+=replay-1;
    int ready[PREFILL], cursor=0, count=0, proposed=0, accepted=0;
    int cost[TILE+1]={0}, retryAt[TILE+1]={0}, skipped=0;
    while (generated<limit) {
        if (generated<replay) next=((const int *)prior.bytes)[generated];
        if (history) {
            history[prefix+generated]=symbols[next];
            output[generated]=next;
        }
        // An analysis terminator already supplies the first token of
        // finalTransition. Reuse it and force the remaining header.
        if (plan && phase==ANALYSIS_TEXT && next>=199998) {
            next=finalTransition[0];
            transitionAt=generated;
        }
        generated++;
        if (guide && guide_done(guide)) { stopped=YES; break; }
        if (next==200002 || next==199999 || (phase==FINAL_TEXT && next==200007)) { stopped=YES; break; }
        // Keep Harmony control tokens out of both text channels.
        NSData *p=pieces[next];
        if (guide && phase==FINAL_TEXT) {
            if (!visible++) first=NSProcessInfo.processInfo.systemUptime-start;
        } else if (next==200005) phase=CHANNEL;
        else if (phase==CHANNEL) {
            if ([p isEqual:[@"final" dataUsingEncoding:NSUTF8StringEncoding]]) phase=FINAL_HEADER;
            else if ([p isEqual:[@"analysis" dataUsingEncoding:NSUTF8StringEncoding]]) phase=ANALYSIS_HEADER;
            else phase=OTHER;
        } else if (phase==FINAL_HEADER) {
            phase=next==200008 ? FINAL_TEXT : OTHER;
            if (phase==FINAL_TEXT) finalHeader=generated-3;
        } else if (phase==ANALYSIS_HEADER) {
            phase=next==200008 ? ANALYSIS_TEXT : OTHER;
        } else if (phase==ANALYSIS_TEXT) {
            if (next<199998) {
                reasoning++;
                if (stream && stream_piece(fd,event,@"reasoning_content",analysis,p)) return 0;
                if (reasoning==reasoningLimit) transitionAt=generated;
            }
            else phase=OTHER;
        } else if (phase==FINAL_TEXT && next<199998) {
            if (!visible++) first=NSProcessInfo.processInfo.systemUptime-start;
            if (reply && (fwrite(p.bytes,1,p.length,stdout)!=p.length || fflush(stdout))) return 500;
            if (!stream) [text appendData:p];
            else if (stream_piece(fd,event,@"content",text,p)) return 0;
        }
        if (generated==limit) break;
        if (generated<replay) continue;
        if (cursor==count) {
            int input[PREFILL]={next};
            int room=MIN(tileWidth,limit-generated);
            // A length-limited replay can end partway through this header.
            // Advance KV in batches without scoring known control tokens.
            int offset=generated-transitionAt;
            if (transitionAt>=0 && offset<TRANSITION_COUNT) {
                // Known header tokens can use the wide Chapel prefill tile.
                // Score only the first answer row, leaving sampling to its
                // normal path when a grammar or temperature is active.
                int width=tileWidth==1 ? 1 : promptWidth;
                int headers=MIN(MIN(width,limit-generated),TRANSITION_COUNT-offset);
                int predict=!custom && headers<width && generated+headers<limit;
                count=headers+predict;
                memcpy(ready,finalTransition+offset,headers*sizeof(int));
                memcpy(input+1,ready,(count-1)*sizeof(int));
                if (forward(input,pos,count,predict,ready+headers)) return stream ? 0 : 500;
                pos+=count;
                forced+=headers;
                cursor=1;
                next=ready[0];
                continue;
            }
            if (custom) {
                if (forward(input,pos++,1,1,ready)) return stream ? 0 : 500;
                if (plan && phase!=FINAL_TEXT)
                    next=planning.temperature>0 ? sample_metal(&planning,&rng) : ready[0];
                else next=sample_metal(sampling,&rng);
                if (next<0) return stream ? 0 : 500;
                continue;
            }
            // Never stage a speculative prediction past the cap.
            if (phase==ANALYSIS_TEXT && reasoningLimit>reasoning)
                room=MIN(room,reasoningLimit-reasoning);
            double draftStart=NSProcessInfo.processInfo.systemUptime;
            int guesses=!noDraft && room>1 ? gpt_draft(history,prefix+generated,input+1,room-1) : 0;
            for (int j=1;j<=guesses;j++) {
                if (input[j]>=VOCAB && input[j]<VOCAB+1000) input[j]=decimalToken[input[j]-VOCAB];
                if (input[j]<0 || input[j]>=199998) { guesses=j-1; break; }
            }
            int offered=guesses;
            guesses=draft_width(guesses,generated,cost,retryAt);
            if (offered && !guesses) skipped++;
            int rows=1+guesses;
            count=verify(input,pos,rows,ready);
            if (count<1) return stream ? 0 : 500;
            proposed+=guesses;
            accepted+=count-1;
            // Timing can only suppress future proposals. Every emitted ID
            // remains a full target prediction, including the correction.
            if (!noDraft && tileWidth>1) {
                double us=(lastCompute-draftStart)*1e6;
                bench_verify(benchmarkStats,offered,rows,count,us);
                int delay=cf_draft_delay(cost,rows,count,(int)MIN(us,INT_MAX));
                retryAt[rows]=generated+count+delay;
                if (traceMetal || traceDraft) fprintf(stderr,"Metal verify offered=%d rows=%d useful=%d us=%.0f delay=%d\n",
                    offered,rows,count,us,delay);
            }
            cursor=0;
            pos+=count;
        }
        next=ready[cursor++];
    }
    double end=NSProcessInfo.processInfo.systemUptime;
    if (completion) {
        completion.length=generated*sizeof(int);
        active->output=completion;
        active->reasoningLimit=reasoningLimit;
        active->stop=stopped;
        // Never overwrite the continuation of an unfinished generation.
        active->replyStart=stopped && !direct && visible ? finalHeader : 0;
        active->prepared=0;
    }
    GenerationTiming timing;
    generation_timing(&timing,(int)tokens.count,cached,generated-forced,replay,start,decode,end);
    if (benchmarkStats) {
        benchmarkStats->generated=generated;
        benchmarkStats->timing=timing;
        benchmarkStats->cached=cached;
    }
    if (reply && (putchar('\n')==EOF || fflush(stdout))) return 500;
    if (!silent && replay) fprintf(stderr,"Metal: %d verified completion tokens replayed\n",replay);
    if (!silent && proposed) fprintf(stderr,"Metal: %d/%d draft tokens accepted\n",accepted,proposed);
    if (traceMetal) fprintf(stderr,"Metal draft skipped=%d baseline_us=%d\n",skipped,cost[1]);
    if (!silent && decoding) fprintf(stderr,"Metal: %lu prompt (%d cached) in %.3fs, %d generated, "
        "%.2f decode tok/s, %d visible, %.2f visible tok/s end-to-end, first visible %.3fs\n",
        (unsigned long)tokens.count,cached,decode-start,generated,
        timing.predicted_per_second,visible,visible/(end-start),first);
    NSString *answer=[[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding] ?: @"";
    if (fd<0) {
        if (!answer.length) {
            active->output=nil;
            active->replyStart=active->prepared=0;
            fprintf(stderr,"No visible answer (%d/%d output tokens, %d reasoning). "
                    "Try a larger -n or --effort none.\n",generated,limit,reasoning);
            return 422;
        }
        if (reply) return (*reply=strdup(answer.UTF8String)) ? 0 : 500;
        puts(answer.UTF8String);
        return 0;
    }
    NSString *finish=stopped ? @"stop" : @"length";
    NSDictionary *message=@{@"role":@"assistant",@"content":answer};
    if (guide && stopped) {
        int call=0;
        char *value=guide_result(guide,stream,&call);
        if (!value) return stream ? 0 : 500;
        NSDictionary *delta;
        if (call) {
            NSString *list=[NSString stringWithFormat:@"[%s]",value];
            NSData *data=[list dataUsingEncoding:NSUTF8StringEncoding];
            NSArray *items=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (![items isKindOfClass:NSArray.class] || items.count!=call) {
                free(value); return stream ? 0 : 500;
            }
            finish=@"tool_calls";
            delta=@{@"tool_calls":items};
            message=@{@"role":@"assistant",@"content":NSNull.null,@"tool_calls":items};
        } else {
            answer=[NSString stringWithUTF8String:value];
            if (!answer) { free(value); return stream ? 0 : 500; }
            delta=@{@"content":answer};
            message=@{@"role":@"assistant",@"content":answer};
        }
        free(value);
        if (stream) {
            event[@"choices"]=@[@{@"index":@0,@"delta":delta,@"finish_reason":NSNull.null}];
            if (emit(fd,event,YES)) return 0;
        }
    }
    NSDictionary *counts=@{@"prompt_tokens":@(tokens.count),@"completion_tokens":@(generated),
        @"completion_tokens_details":@{@"cached_tokens":@(replay),@"reasoning_tokens":@(reasoning),
            @"reasoning_budget_reached":(transitionAt>=0 && reasoning==reasoningLimit ? @YES : @NO),@"forced_tokens":@(forced),
            @"accepted_prediction_tokens":@(accepted),@"rejected_prediction_tokens":@(proposed-accepted)},
        @"prompt_tokens_details":@{@"cached_tokens":@(cached)},
        @"total_tokens":@(tokens.count+generated)};
    NSDictionary *times=@{@"prompt_n":@(timing.prompt_n),@"prompt_ms":@(timing.prompt_ms),
        @"predicted_n":@(timing.predicted_n),@"predicted_ms":@(timing.predicted_ms),
        @"predicted_per_second":@(timing.predicted_per_second)};
    if (!stream) {
        const char *header="HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n";
        if (send_bytes(fd,header,(int)strlen(header))) return 0;
        event[@"choices"]=@[@{@"index":@0,@"message":message,@"finish_reason":finish}];
        event[@"usage"]=counts;
        event[@"timings"]=times;
        emit(fd,event,NO);
    } else {
        event[@"choices"]=@[@{@"index":@0,@"delta":@{},@"finish_reason":finish}];
        if (emit(fd,event,YES)) return 0;
        if (usage) {
            event[@"choices"]=@[];
            event[@"usage"]=counts;
            event[@"timings"]=times;
            if (emit(fd,event,YES)) return 0;
        }
        send_bytes(fd,"data: [DONE]\n\n",14);
    }
    return 0;
}

int gpt_metal_decision(const char *prompt,Guide *guide) {
    @autoreleasepool {
        NSString *text=[NSString stringWithUTF8String:prompt];
        if (!text || !guide) return -1;
        Sampling sampling={.top_p=1,.guide=guide};
        int n=0;
        int rc=generate(-1,@[@{@"role":@"user",@"content":text}],1,NO,NO,@"none",0,&sampling,&n,NULL);
        return rc ? (rc==400 ? -1 : -2) : n;
    }
}

int gpt_metal_console(const char *body,int limit,char **reply) {
    @autoreleasepool {
        NSData *data=[NSData dataWithBytesNoCopy:(void *)body length:strlen(body) freeWhenDone:NO];
        NSDictionary *req=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        return generate(-1,req[@"messages"],limit,NO,NO,defaultEffort,defaultReasoningLimit,NULL,NULL,reply);
    }
}

int gpt_metal_request(int fd,const char *body,int limit,Guide *guide) {
    @autoreleasepool {
        if (fd<0) {
            NSString *text=[NSString stringWithUTF8String:body];
            return text ? generate(fd,@[@{@"role":@"user",@"content":text}],limit,NO,NO,
                defaultEffort,defaultReasoningLimit,NULL,NULL,NULL) : 400;
        }
        NSData *data=[NSData dataWithBytesNoCopy:(void *)body length:strlen(body) freeWhenDone:NO];
        id req=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![req isKindOfClass:NSDictionary.class] || ![req[@"model"] isKindOfClass:NSString.class]) return 400;
        if (![req[@"model"] isEqual:@"gpt-oss:20b"]) return 404;
        // The gateway compiles tools into the guide and renders call history.
        if (![req[@"messages"] isKindOfClass:NSArray.class] || ![req[@"messages"] count] ||
            req[@"tools"]) return 400;
        Sampling sampling={.top_p=1,.seed=-1,.guide=guide};
        int field=0;
        for (NSString *key in @[@"temperature",@"top_p",@"top_k",@"seed"]) {
            id v=req[key];
            if (v && (![v isKindOfClass:NSNumber.class] ||
                CFGetTypeID((__bridge CFTypeRef)v)==CFBooleanGetTypeID() ||
                set_sampling(&sampling,field,[v doubleValue]))) return 400;
            field++;
        }
        id n=req[@"max_completion_tokens"] ?: req[@"max_tokens"];
        id stream=req[@"stream"] ?: @NO;
        id options=req[@"stream_options"] ?: @{};
        if ((n && (![n isKindOfClass:NSNumber.class] || [n doubleValue]!=[n intValue] ||
            [n intValue]<1 || [n intValue]>context)) || ![stream isKindOfClass:NSNumber.class] ||
            ![options isKindOfClass:NSDictionary.class]) return 400;
        id effort=req[@"reasoning_effort"] ?: defaultEffort;
        if (effort && ![@[@"low",@"medium",@"high",@"none",@"off"] containsObject:effort]) return 400;
        id cap=req[@"max_reasoning_tokens"];
        if (cap && (![cap isKindOfClass:NSNumber.class] ||
            CFGetTypeID((__bridge CFTypeRef)cap)==CFBooleanGetTypeID() ||
            [cap doubleValue]!=[cap intValue] || [cap intValue]<0 || [cap intValue]>context)) return 400;
        return generate(fd,req[@"messages"],[n intValue],[stream boolValue],
            [options[@"include_usage"] isEqual:@YES],effort,cap ? [cap intValue] : defaultReasoningLimit,&sampling,NULL,NULL);
    }
}
