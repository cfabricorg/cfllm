// The draft has no KV of its own. Its three local blocks attend to
// target layer 58, and the final global block attends to layer 59.
static Pipeline g4Top,g4BF,g4DraftNorm;
static Buffer draftWeights,targetHidden;
static int targetFirst,targetRows;

static Buffer g4_top(Encoder enc,Buffer logits,int rows) {
    Buffer peaks=scratch(@"g4.peaks",rows*512*8);
    Buffer ids=scratch(@"g4.ids",rows*4);
    if (!ids || !peaks) return nil;
    [enc setBuffer:logits offset:0 atIndex:0];
    [enc setBuffer:peaks offset:0 atIndex:1];
    [enc setBuffer:ids offset:0 atIndex:2];
    for (unsigned last=0;last<=1;last++) {
        [enc setBytes:&last length:4 atIndex:3];
        launch(enc,g4Top,rows*128*(last ? 1 : 512));
    }
    return ids;
}

static G4Assistant *g4_assistant(void) {
    draftWeights=[gpu newBufferWithLength:sizeof(G4Assistant) options:MTLResourceStorageModeShared];
    return draftWeights.contents;
}

static void draft_weight(Encoder enc,const void *w,int index) {
    NSUInteger offset=(const char *)w-(const char *)draftWeights.contents;
    [enc setBuffer:draftWeights offset:offset atIndex:index];
}

static void draft_linear(Encoder enc,const unsigned short *w,Buffer x,Buffer out,int rows,int cols) {
    draft_weight(enc,w,0);
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&cols length:4 atIndex:3];
    launch(enc,g4BF,rows*32);
}

static void draft_norm(Encoder enc,Buffer x,const float *w,Buffer y,int add,float scale) {
    [enc setBuffer:x offset:0 atIndex:0];
    draft_weight(enc,w,1);
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&scale length:4 atIndex:3];
    [enc setBytes:&add length:4 atIndex:4];
    launch(enc,g4DraftNorm,128);
}

static int g4_guess(int pos,int hidden,const float *embedding,const float *local,
                    const float *global,int *winner) {
    if (!draftWeights || !targetHidden || hidden>=targetRows || pos<1) return 1;
    @autoreleasepool {
        const G4Assistant *w=draftWeights.contents;
        Buffer join=scratch(@"g4.join",2*G4_D*4),state=scratch(@"g4.state",G4_D*4);
        Buffer x=scratch(@"g4.ax",G4A_D*4),h=scratch(@"g4.ah",G4A_D*4);
        Buffer q=scratch(@"g4.aq",2*G4A_Q*4),a=scratch(@"g4.aa",2*G4A_Q*4);
        Buffer angles=scratch(@"g4.angles",768*4),logits=scratch(@"g4.logits",G4_VOCAB*4);
        if (!join || !state || !x || !h || !q || !a || !angles || !logits) return 1;
        memcpy(join.contents,embedding,G4_D*4);
        const float *previous=hidden<0 ? state.contents :
            (float *)targetHidden.contents+(targetFirst+hidden)*G4_D;
        memcpy((float *)join.contents+G4_D,previous,G4_D*4);
        memcpy(angles.contents,local,256*4);
        memcpy((float *)angles.contents+256,global,512*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        Encoder enc=[cmd computeCommandEncoder];
        draft_linear(enc,w->pre,join,x,G4A_D,2*G4_D);
        for (int i=0;i<G4A_LAYERS;i++) {
            const G4AssistantLayer *b=w->layers+i;
            int wide=i==G4A_LAYERS-1,width=wide ? 512 : 256;
            int offset=i*G4A_Q*G4A_D;
            Buffer cache=g4Cache[G4_LAYERS-2+wide];
            draft_norm(enc,x,b->input,h,0,1);
            draft_linear(enc,w->q+offset,h,q,G4_HEADS*width,G4A_D);
            // Launch only Q heads. No draft can write target KV.
            unsigned cfg[]={width,wide ? 2048 : 4096,1,0};
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:cache offset:0 atIndex:1];
            draft_weight(enc,b->qn,2);
            draft_weight(enc,b->qn,3);
            [enc setBuffer:angles offset:wide*256*4 atIndex:4];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:5];
            launch(enc,g4Prepare,G4_HEADS*32);
            cfg[2]=pos-1;
            [enc setBuffer:a offset:0 atIndex:2];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            launch(enc,g4Attention[wide],G4_HEADS*128);
            draft_linear(enc,w->o+offset,a,h,G4A_D,G4_HEADS*width);
            draft_norm(enc,h,b->post,x,1,1);
            draft_norm(enc,x,b->ffn,h,0,1);
            // Gate and up are adjacent in G4AssistantLayer.
            draft_linear(enc,b->gate,h,q,2*G4A_FF,G4A_D);
            unsigned count=G4A_FF/4;
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBytes:&count length:4 atIndex:1];
            launch(enc,g4Geglu,count);
            draft_linear(enc,b->down,q,h,G4A_D,G4A_FF);
            draft_norm(enc,h,b->out,x,1,b->scale);
        }
        draft_norm(enc,x,w->norm,h,0,1);
        draft_linear(enc,w->head,h,logits,G4_VOCAB,G4A_D);
        Buffer ids=g4_top(enc,logits,1);
        draft_linear(enc,w->post,h,state,G4_D,G4A_D);
        if (!ids || finish(cmd,enc)) return 1;
        *winner=*(int *)ids.contents;
        return *winner<0;
    }
}
