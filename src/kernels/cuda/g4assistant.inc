// The assistant only reads target KV. Each proposal uses the same
// position and rotated query angles until the next target verification.
int cuda_g4_assistant(G4Cuda *g,const G4Assistant *weights) {
    unsigned long addr;
    if (!g || !weights || g->assistant || LOAD_KERNEL(g->join,g4draft) ||
        LOAD_KERNEL(g->bf,bf16) ||
        check(alloc_device(&addr,sizeof(*weights)),"allocate Gemma assistant")) return 1;
    if (g4_upload(addr,(const unsigned char *)weights,sizeof(*weights))) {
        check(free_device(addr),"free incomplete Gemma assistant");
        return 1;
    }
    g->assistant=(G4Assistant *)addr;
    return 0;
}

static int g4a_linear(G4Cuda *g,const unsigned short *w,float *x,float *out,int rows,int cols) {
    unsigned long args[]={(unsigned long)w,(unsigned long)x,(unsigned long)out,rows,cols};
    return g4_grid(g,g->bf,rows/4,128,args,sizeof(args));
}

static int g4a_norm(G4Cuda *g,float *x,const float *w,float *out,int add,const float *scale) {
    unsigned long args[]={(unsigned long)x,(unsigned long)w,(unsigned long)out,G4A_D,add,(unsigned long)scale};
    return g4_grid(g,g->norm,1,256,args,sizeof(args));
}

static int g4a_layer(G4Cuda *g,int i,int pos) {
    G4Work *s=g->work;
    const G4Assistant *a=g->assistant;
    const G4AssistantLayer *b=a->layers+i;
    int global=i==G4A_LAYERS-1,width=global ? 512 : 256;
    int parts=g4_parts(width,pos,1),offset=i*G4A_Q*G4A_D;
    unsigned long rope[]={(unsigned long)s->q,0,0,(unsigned long)b->qn,0,
                          (unsigned long)(global ? s->global : s->local),width,global ? 2048 : 4096};
    unsigned long attn[]={(unsigned long)s->q,(unsigned long)g->key[global],
        (unsigned long)g->value[global],(unsigned long)(parts>1 ? g->partial : s->a),pos-1,width,1,parts};
    unsigned long merge[]={(unsigned long)g->partial,0,(unsigned long)s->a,parts,G4_HEADS,width,width};
    unsigned long act[]={(unsigned long)s->gate,(unsigned long)s->up,G4A_FF};
    float *x=s->x+G4_D;
    return g4a_norm(g,x,b->input,s->h,0,NULL) ||
           g4a_linear(g,a->q+offset,s->h,s->q,G4_HEADS*width,G4A_D) ||
           g4_grid(g,g->rope,G4_HEADS,width/2,rope,sizeof(rope)) ||
           g4_grid(g,g->attend,G4_HEADS*parts,256,attn,sizeof(attn)) ||
           (parts>1 && g4_grid(g,g->merge,G4_HEADS*width/128,128,merge,sizeof(merge))) ||
           g4a_linear(g,a->o+offset,s->a,s->h,G4A_D,G4_HEADS*width) ||
           g4a_norm(g,s->h,b->post,x,1,NULL) ||
           g4a_norm(g,x,b->ffn,s->h,0,NULL) ||
           g4a_linear(g,b->gate,s->h,s->gate,G4A_FF,G4A_D) ||
           g4a_linear(g,b->up,s->h,s->up,G4A_FF,G4A_D) ||
           g4_grid(g,g->act,G4A_FF/256,256,act,sizeof(act)) ||
           g4a_linear(g,b->down,s->gate,s->h,G4A_D,G4A_FF) ||
           g4a_norm(g,s->h,b->out,x,1,&b->scale);
}

int cuda_g4_guess(G4Cuda *g,int pos,int hidden,const float *embedding,
                  const float *local,const float *global,int *id,G4Prediction *p) {
    if (!g || !g->assistant || pos<1 || pos>g->pos || hidden<0 || hidden>=G4_BATCH) return 1;
    const G4Assistant *a=g->assistant;
    G4Work *s=g->work;
    g->used=0;
    int bad=check(upload((unsigned long)s->x,embedding,G4_D*sizeof(float)),"draft token") ||
            check(upload((unsigned long)s->local,local,256*sizeof(float)),"draft angles") ||
            check(upload((unsigned long)s->global,global,512*sizeof(float)),"draft angles");
    if (check(sync_stream(NULL),"finish draft inputs") || bad) return 1;
    unsigned long join[]={(unsigned long)s->x,(unsigned long)(s->h+hidden*G4_D),
                          (unsigned long)a->pre,(unsigned long)(s->x+G4_D),G4A_D,G4_D};
    bad=g4_grid(g,g->join,G4A_D/4,128,join,sizeof(join));
    for (int i=0;i<G4A_LAYERS && !bad;i++) bad=g4a_layer(g,i,pos);
    if (!bad)
        bad=g4a_norm(g,s->x+G4_D,a->norm,s->h,0,NULL) ||
            g4a_linear(g,a->head,s->h,s->logits,G4_VOCAB,G4A_D) ||
            g4_peaks(g,s->logits,1) ||
            g4a_linear(g,a->post,s->h,s->h+G4_D,G4_D,G4A_D);
    if (check(sync_stream(WORKER_STREAM),"synchronize Gemma assistant") || bad) return 1;
    if (g4_winners(g->host,id,1)) return 1;
    if (p) {
        // The recurrent projection reads s->h and writes a disjoint row.
        if (check(g4_download(p->x,(unsigned long)s->h,sizeof(p->x)),"read draft feature")) return 1;
        p->base=*id;
        for (int i=0;i<HEAD_PARTS;i++) {
            p->score[i]=g->host->winners[i];
            p->id[i]=(int)g->host->winners[HEAD_ROWS*HEAD_PARTS+i];
        }
    }
    return 0;
}
