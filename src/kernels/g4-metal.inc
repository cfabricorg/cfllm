// Gemma uses the same packed GGUF projections and mapped weight views
// as Flash. One worker owns all 60 KV buffers for the model lifetime.
#include "g4-metal.h"
_Static_assert(G4_METAL_TILE<=FLASH_METAL_ROWS,"Metal batch too large");

static Pipeline g4Prepare,g4Attention[2],g4Post,g4Geglu,g4PackPrompt,g4Prompt[3],g4Q4[3],g4Q6[4];
static Buffer g4Cache[G4_LAYERS];

static FlashMatrix g4_matrix(const G4Matrix *m) {
    return (FlashMatrix){m->data,m->type,m->cols,m->rows,1,m->stride};
}

static FlashMatrix g4_vector(const float *p,int n) {
    return (FlashMatrix){(const unsigned char *)p,GG_F32,n,1,1,n*4};
}

static int g4_project(Encoder enc,Buffer x,Buffer out,int n,const FlashMatrix **mat,int count) {
    // Fuse compatible QKV and gate/up matrices into one packed grid.
    if ((n==1 && (count>1 || mat[0]->type!=GG_Q6_K)) || (n>4 && n<8))
        return projections(enc,x,out,n,mat,count);
    Buffer packed=nil;
    int dst=0;
    for (int i=0;i<count;i++) {
        const FlashMatrix *w=mat[i];
        if (w->type==GG_Q4_K || n<=4) {
            // All matrices in a projection share the same activation rows.
            if (n>=8 && !packed) {
                unsigned packShape[]={w->cols,n};
                packed=scratch(@"g4.packed",w->cols*((n+7)&~7)*sizeof(float));
                if (!packed) return 1;
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:packed offset:0 atIndex:1];
                [enc setBytes:packShape length:sizeof(packShape) atIndex:2];
                launch(enc,g4PackPrompt,w->cols);
            }
            if (bind_weight(enc,w,0)) return 1;
            [enc setBuffer:(packed ? packed : x) offset:0 atIndex:1];
            [enc setBuffer:out offset:dst*4 atIndex:2];
            unsigned shape[]={w->cols,w->rows,n,0};
            [enc setBytes:shape length:sizeof(shape) atIndex:3];
            // Gemma rows are multiples of 256, including compact FFNs.
            if (n<=4) {
                int q6=w->type==GG_Q6_K;
                int groups=w->rows/8;
                if (q6 && n==2) groups*=2; // Two output rows per SIMD group.
                [enc setComputePipelineState:(q6 ? g4Q6[n-1] : g4Q4[n-2])];
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            } else {
                [enc setComputePipelineState:g4Prompt[(n-1)/8]];
                [enc dispatchThreadgroups:MTLSizeMake(w->rows/8,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
        } else if (encode_rows_at(enc,w,x,out,n,0,dst)) return 1;
        dst+=w->rows*n;
    }
    return 0;
}

static int g4_post(Encoder enc,Buffer x,Buffer h,const float *w,float gain,int n) {
    FlashMatrix weight=g4_vector(w,G4_D);
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:h offset:0 atIndex:1];
    if (bind_weight(enc,&weight,2)) return 1;
    [enc setBytes:&gain length:4 atIndex:3];
    launch(enc,g4Post,n*128);
    return 0;
}

static int g4_layer(Encoder enc,const G4Layer *b,Buffer cache,Buffer x,Buffer h,
                    Buffer tmp,Buffer a,Buffer angles,int pos,int n) {
    FlashMatrix input=g4_vector(b->input,G4_D),ffn=g4_vector(b->ffn,G4_D);
    FlashMatrix q=g4_matrix(&b->q),k=g4_matrix(&b->k),v=g4_matrix(&b->v),o=g4_matrix(&b->o);
    FlashMatrix qn=g4_vector(b->qnorm,b->width),kn=g4_vector(b->knorm,b->width);
    const FlashMatrix *qkv[]={&q,&k,&v};
    if (add_norm(enc,x,x,h,&input,G4_D,n,0) ||
        g4_project(enc,h,tmp,n,qkv,b->v.data ? 3 : 2)) return 1;

    unsigned cfg[]={b->width,b->kv,n,g4_slot(b,pos)};
    [enc setBuffer:tmp offset:0 atIndex:0];
    [enc setBuffer:cache offset:0 atIndex:1];
    if (bind_weight(enc,&qn,2) || bind_weight(enc,&kn,3)) return 1;
    [enc setBuffer:angles offset:0 atIndex:4];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:5];
    launch(enc,g4Prepare,n*(G4_HEADS+2*b->kv/b->width)*32);
    cfg[2]=pos;
    [enc setBuffer:a offset:0 atIndex:2];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
    launch(enc,g4Attention[b->width==512],n*G4_HEADS*128);

    FlashMatrix gate=g4_matrix(&b->gate),up=g4_matrix(&b->up),down=g4_matrix(&b->down);
    const FlashMatrix *pair[]={&gate,&up};
    if (g4_project(enc,a,h,n,(const FlashMatrix *[]){&o},1) || g4_post(enc,x,h,b->post,1,n) ||
        add_norm(enc,x,x,h,&ffn,G4_D,n,0) || g4_project(enc,h,tmp,n,pair,2)) return 1;
    unsigned count=gate.rows*n/4;
    [enc setBuffer:tmp offset:0 atIndex:0];
    [enc setBytes:&count length:4 atIndex:1];
    launch(enc,g4Geglu,count);
    return g4_project(enc,tmp,h,n,(const FlashMatrix *[]){&down},1) || g4_post(enc,x,h,b->out,*b->scale,n);
}

#include "g4-draft.inc"

static int g4_forward(const G4Model *m,int pos,int n,float *rows,const float *local,
                      const float *global,int outputs,int *best,float **scores) {
    if (n<1 || n>G4_METAL_TILE || outputs>G4_METAL_OUTPUTS || outputs>n) return 1;
    @autoreleasepool {
        Buffer x=scratch(@"g4.x",n*G4_D*4),h=scratch(@"g4.h",input_rows(n)*G4_D*4);
        Buffer tmp=scratch(@"g4.tmp",n*2*G4_FF*4),a=scratch(@"g4.a",input_rows(n)*G4_HEADS*512*4);
        Buffer near=scratch(@"g4.local",n*256*4),far=scratch(@"g4.global",n*512*4);
        if (!x || !h || !tmp || !a || !near || !far) return 1;
        memcpy(x.contents,rows,n*G4_D*4);
        memcpy(near.contents,local,n*256*4);
        memcpy(far.contents,global,n*512*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        for (int i=0;i<G4_LAYERS;i++) {
            const G4Layer *b=m->layers+i;
            if (g4_layer(enc,b,g4Cache[i],x,h,tmp,a,b->width==256 ? near : far,pos,n)) return 1;
        }
        Buffer ids=nil;
        if (outputs) {
            Buffer logits=scratch(@"g4.logits",outputs*G4_VOCAB*4);
            FlashMatrix norm=g4_vector(m->norm,G4_D),embed=g4_matrix(&m->embed);
            if (!logits || add_norm(enc,x,x,h,&norm,G4_D,n,0)) return 1;
            // Decode reads the entire tied embedding every step. Use
            // the same packed kernel as the other single-row projections.
            if (outputs==n) {
                if (g4_project(enc,h,logits,n,(const FlashMatrix *[]){&embed},1)) return 1;
            } else if (encode_rows_at(enc,&embed,h,logits,outputs,n-outputs,0)) return 1;
            if (scores) *scores=logits.contents;
            else if (!(ids=g4_top(enc,logits,outputs))) return 1;
            if (draftWeights) {
                targetHidden=h;
                targetFirst=n-outputs;
                targetRows=outputs;
            }
        }
        if (finish(cmd,enc)) return 1;
        if (ids) {
            memcpy(best,ids.contents,outputs*sizeof(int));
            for (int i=0;i<outputs;i++) if (best[i]<0) return 1;
        }
        if (!outputs) memcpy(rows+(n-1)*G4_D,(float *)x.contents+(n-1)*G4_D,G4_D*4);
        return 0;
    }
}

static void g4_close_metal(void) {
    for (int i=0;i<G4_LAYERS;i++) g4Cache[i]=nil;
    targetHidden=nil;
    draftWeights=nil;
    close_model();
}

const G4Metal *g4_metal_open_v2(const G4Model *m,int cap) {
    static const G4Metal api={g4_forward,g4_close_metal,g4_assistant,g4_guess};
    if (m->staged || cap<1 || cap>G4_CONTEXT) return NULL;
    @autoreleasepool {
        NSError *err=nil;
        NSString *code=[NSString stringWithContentsOfFile:@"src/kernels/g4.metal"
            encoding:NSUTF8StringEncoding error:&err];
        if (!code) { NSLog(@"%@",err); return NULL; }
        const char *opt=getenv("CFLLM_G4_KV_HALF");
        int halfKV=opt && !strcmp(opt,"1");
        if (halfKV) code=[@"#define G4_HALF_KV 1\n" stringByAppendingString:code];
        int hist[15]={[GG_Q4_K]=1,[GG_Q6_K]=1};
        if (!open_packed(m->mapping,m->size,hist)) return NULL;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:code options:nil error:&err];
        struct {
            Pipeline __strong *slot;
            NSString *name;
            unsigned index,value;
        } kernels[]={
            {&g4Q6[0],@"g4_q6",2,1},
            {&g4Q6[1],@"g4_q6",2,2},
            {&g4Q4[0],@"g4_verify_q4",3,2},
            {&g4Q4[1],@"g4_verify_q4",3,3},
            {&g4Q4[2],@"g4_verify_q4",3,4},
            {&g4Q6[2],@"g4_verify_q6",3,3},
            {&g4Q6[3],@"g4_verify_q6",3,4},
            {&g4Top,@"g4_top",0,0},
            {&g4BF,@"g4_bf16",0,0},
            {&g4DraftNorm,@"g4_draft_norm",0,0},
            {&g4Prepare,@"g4_prepare",0,0},
            {&g4Post,@"g4_post",0,0},
            {&g4Geglu,@"g4_geglu",0,0},
            {&g4PackPrompt,@"g4_pack_prompt",0,0},
            {&g4Prompt[0],@"g4_prompt_q4",0,1},
            {&g4Prompt[1],@"g4_prompt_q4",0,2},
            {&g4Prompt[2],@"g4_prompt_q4",0,3},
            {&g4Attention[0],@"g4_attention",1,256},
            {&g4Attention[1],@"g4_attention",1,512},
        };
        for (int i=0;i<sizeof(kernels)/sizeof(*kernels);i++) {
            MTLFunctionConstantValues *values=[MTLFunctionConstantValues new];
            if (kernels[i].value)
                [values setConstantValue:&kernels[i].value type:MTLDataTypeUInt atIndex:kernels[i].index];
            id<MTLFunction> fn=[lib newFunctionWithName:kernels[i].name constantValues:values error:&err];
            Pipeline p=fn ? [gpu newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (p.threadExecutionWidth!=32) {
                NSLog(@"Gemma Metal: %@",err);
                g4_close_metal();
                return NULL;
            }
            *kernels[i].slot=p;
        }
        for (int i=0;i<G4_LAYERS;i++) {
            long bytes=(halfKV ? 4 : 8)*g4_span(m->layers+i,cap);
            g4Cache[i]=[gpu newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!g4Cache[i]) { g4_close_metal(); return NULL; }
        }
        return &api;
    }
}
