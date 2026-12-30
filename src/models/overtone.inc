// Called at startup after the coherent CUDA target has been loaded.
// All draft projections are private BF16 copies. The verifier can use
// exactly the same weights and packed tiles as target-only generation.
static int bd_tensor(TensorFile *f,const char *name,int r,int c,Tensor *w) {
    if (tensor_get(f,name,w) || strcmp(w->dtype,"BF16") || w->rank!=(c ? 2 : 1) ||
        w->shape[0]!=r || (c && w->shape[1]!=c)) {
        fprintf(stderr,"Bad OVERTONE tensor %s\n",name);
        return 1;
    }
    return 0;
}

static int bd_read(TensorFile *f,const char *name,int r,int c,float *out) {
    Tensor v;
    if (bd_tensor(f,name,r,c,&v)) return 1;
    widen(out,v.data,r*(c ? c : 1));
    return 0;
}

static int bd_sampler_load(TensorFile *f,BDSampler *s) {
    return bd_tensor(f,"coupled_sampler.w_h.weight",1024,2048,&s->wh) ||
           bd_tensor(f,"coupled_sampler.w_e.weight",1024,2048,&s->we) ||
           bd_tensor(f,"coupled_sampler.gru.weight_ih_l0",3072,1024,&s->wx) ||
           bd_tensor(f,"coupled_sampler.gru.weight_hh_l0",3072,1024,&s->wr) ||
           bd_tensor(f,"coupled_sampler.out_proj.weight",2048,1024,&s->out) ||
           bd_tensor(f,"coupled_sampler.norm_h.weight",2048,0,&s->nh) ||
           bd_tensor(f,"coupled_sampler.norm_e.weight",2048,0,&s->ne) ||
           bd_tensor(f,"coupled_sampler.init_norm.weight",1024,0,&s->init) ||
           bd_tensor(f,"coupled_sampler.in_norm.weight",1024,0,&s->input) ||
           bd_tensor(f,"coupled_sampler.out_norm.weight",1024,0,&s->output) ||
           bd_tensor(f,"coupled_sampler.pool_score.weight",1,1024,&s->pool) ||
           bd_read(f,"coupled_sampler.w_stat.weight",1024,4,s->stats) ||
           bd_read(f,"coupled_sampler.w_stat.bias",1024,0,s->bias) ||
           bd_read(f,"coupled_sampler.slot_emb",31,1024,s->slots) ||
           bd_read(f,"coupled_sampler.gru.bias_ih_l0",3072,0,s->bx) ||
           bd_read(f,"coupled_sampler.gru.bias_hh_l0",3072,0,s->br);
}

static int bd_merge(TensorFile *f,Layer *l,const char *name,int r,int c,Tensor *w) {
    char key[192];
    int rank=r==1 ? 1 : 128;
    Tensor a,b;
    snprintf(key,sizeof(key),"block_diffusion.layers.%d.%s.A",l->number,name);
    if (bd_tensor(f,key,rank,c,&a)) return 1;
    snprintf(key,sizeof(key),"block_diffusion.layers.%d.%s.B",l->number,name);
    if (bd_tensor(f,key,r,rank,&b)) return 1;
    snprintf(key,sizeof(key),"@%s.weight",name);
    if (bf16(l,key,w,r,c)) return 1;
    BDLayer *p=overtone.layers+l->number;
    int packed=q_has_tiles() && l->number%4!=3 && (w==p->attn || w==p->attn+1);
    void *merged=malloc(w->bytes);
    // Fault in the destination on CPU before the first mapped GPU write.
    if (merged) memset(merged,0,w->bytes);
    if (!merged || cuda_bd_merge(w->data,a.data,b.data,merged,r,c,rank,packed)) {
        free(merged);
        return 1;
    }
    if (packed) p->packed[w-p->attn]=merged;
    else w->data=merged;
    return 0;
}

static int bd_layer(TensorFile *f,int i,int width,BDLayer *p) {
    Layer l={NULL,i};
    Tensor *a=p->attn,*m=p->mlp;
    if (i%4==3) {
        if (bd_merge(f,&l,"self_attn.q_proj",8192,2048,a) ||
            bd_merge(f,&l,"self_attn.k_proj",512,2048,a+1) ||
            bd_merge(f,&l,"self_attn.v_proj",512,2048,a+2) ||
            bd_merge(f,&l,"self_attn.o_proj",2048,4096,a+3)) return 1;
    } else {
        if (bd_merge(f,&l,"linear_attn.in_proj_qkv",8192,2048,a) ||
            bd_merge(f,&l,"linear_attn.in_proj_z",4096,2048,a+1) ||
            bd_merge(f,&l,"linear_attn.out_proj",2048,4096,a+2)) return 1;
        DeltaWeights *d=recurrent+i;
        if (!d->ready && prepare_delta(&l,d)) return 1;
        Tensor right;
        char key[192];
        snprintf(key,sizeof(key),"block_diffusion.layers.%d.linear_attn.conv_right_weight",i);
        if (tensor_get(f,key,&right) || strcmp(right.dtype,"BF16") || right.rank!=3 ||
            right.shape[0]!=8192 || right.shape[1]!=1 || right.shape[2]!=3) return 1;
        float left[4*8192],future[3*8192],c[32];
        widen(left,d->conv.data,4*8192);
        widen(future,right.data,3*8192);
        for (int j=0;j<8192;j++) {
            for (int k=0;k<4;k++) p->filter[k*8192+j]=left[j*4+k];
            for (int k=0;k<3;k++) p->filter[(4+k)*8192+j]=future[j*3+k];
        }
        snprintf(key,sizeof(key),"block_diffusion.layers.%d.linear_attn.bd_softmax_history_bias",i);
        if (bd_read(f,key,32,0,p->calibration)) return 1;
        snprintf(key,sizeof(key),"block_diffusion.layers.%d.linear_attn.bd_softmax_history_c",i);
        if (bd_read(f,key,32,0,c)) return 1;
        snprintf(key,sizeof(key),"block_diffusion.layers.%d.linear_attn.bd_softmax_logit_scale",i);
        if (bd_read(f,key,32,0,p->calibration+32)) return 1;
        for (int h=0;h<32;h++) p->calibration[h]+=c[h]*log(width/32.);
    }
    return bd_merge(f,&l,"mlp.gate",256,2048,m) ||
           bd_merge(f,&l,"mlp.shared_expert.gate_proj",512,2048,m+1) ||
           bd_merge(f,&l,"mlp.shared_expert.up_proj",512,2048,m+2) ||
           bd_merge(f,&l,"mlp.shared_expert.down_proj",2048,512,m+3) ||
           bd_merge(f,&l,"mlp.shared_expert_gate",1,2048,m+4);
}

int q_overtone_width(void) { return overtone.width; }

int q_overtone_load(const char *dir,int width) {
    if (!gpu || gguf_source || vocab_size!=248320 || (width!=4 && width!=8) || overtone.width ||
        cuda_bd_start()) return 1;
    char path[4096];
    TensorFile stream;
    if (snprintf(path,sizeof(path),"%s/coupled_sampler.safetensors",dir)>=sizeof(path) ||
        tensor_open(&overtone.sampler_file,path,0) ||
        bd_sampler_load(&overtone.sampler_file,&overtone.sampler)) return 1;
    if (snprintf(path,sizeof(path),"%s/diffusion_stream.safetensors",dir)>=sizeof(path) ||
        tensor_open(&stream,path,0)) return 1;
    int bad=bd_read(&stream,"block_diffusion.embed.mask_offset",2048,0,overtone.offset);
    for (int i=0;!bad && i<40;i++) bad=bd_layer(&stream,i,width,overtone.layers+i);
    tensor_close(&stream);
    if (!bad) overtone.width=width;
    return bad;
}

extern void cf_sampler_norm(float *,const unsigned short *,int);
extern void cf_sampler_gru(float *,const float *,const float *,const float *,const float *);

typedef struct {
    int n;
    float *scores;
    const QVocab *selection;
    Choice top[Q_TILE][BD_K];
    float stats[Q_TILE][4];
} BDCandidates;

static void bd_candidates(void *data,int lane,int lanes) {
    BDCandidates *c=data;
    for (int r=lane;r<c->n;r+=lanes) {
        int rows=q_output_rows(c->selection);
        float *scores=c->scores+r*rows;
        if (!c->selection) scores[BD_MASK]=-INFINITY;
        else for (int i=0;i<rows;i+=VOCAB_PAGE) {
            int offset=BD_MASK-q_output_token(c->selection,i);
            if (offset>=0 && offset<VOCAB_PAGE && i+offset<rows) scores[i+offset]=-INFINITY;
        }
        Choice *top=c->top[r];
        top_choices(top,scores,rows,BD_K);
        double total=0,entropy=0;
        for (int i=0;i<rows;i++) total+=expf(scores[i]-top[0].score);
        double lse=log(total)+top[0].score;
        for (int i=0;i<BD_K;i++) {
            double lp=top[i].score-lse;
            top[i].id=q_output_token(c->selection,top[i].id);
            top[i].mass=exp(lp);
            entropy-=top[i].mass*lp;
        }
        c->stats[r][0]=top[0].mass;
        c->stats[r][1]=top[0].mass-top[1].mass;
        c->stats[r][2]=entropy/log((double)BD_K);
        c->stats[r][3]=fmax(-5,fmin(5,lse/20));
    }
}

static void bd_norm(float *v,const Tensor *gain) {
    cf_sampler_norm(v,(const unsigned short *)gain->data,gain->shape[0]);
}

// A small GRU couples otherwise independent top-k choices within the tile.
// Its state starts from a learned pooling of just this block.
static int bd_sample(const QVocab *selection,int anchor,int n,float *hidden,float *scores,int *ids,Tensor *emb,Tensor *head) {
    BDSampler *s=&overtone.sampler;
    BDCandidates candidates={n,scores,selection};
    q_parallel(bd_candidates,&candidates);
    float u[Q_TILE*1024],pool[Q_TILE],high=-INFINITY,h[1024]={0};
    for (int r=0;r<n;r++) bd_norm(hidden+r*2048,&s->nh);
    if (project_tile(n,hidden,&s->wh,u)) return 1;
    for (int r=0;r<n;r++) {
        float *row=u+r*1024;
        for (int j=0;j<1024;j++)
            row[j]+=s->slots[r*1024+j]+s->bias[j]+cf_dot(candidates.stats[r],s->stats+j*4,4);
        pool[r]=cf_bf16_dot(row,(const unsigned short *)s->pool.data,1024);
        if (pool[r]>high) high=pool[r];
    }
    float total=0;
    for (int r=0;r<n;r++) total+=pool[r]=expf(pool[r]-high);
    for (int r=0;r<n;r++) for (int j=0;j<1024;j++) h[j]+=u[r*1024+j]*(pool[r]/total);
    bd_norm(h,&s->init);
    for (int j=0;j<1024;j++) h[j]=tanhf(h[j]);
    for (int r=0;r<n;r++) {
        float e[2048],x[1024],a[3072],b[3072],delta[2048];
        widen(e,emb->data+4096L*anchor,2048);
        bd_norm(e,&s->ne);
        if (project(e,&s->we,x)) return 1;
        for (int j=0;j<1024;j++) x[j]+=u[r*1024+j];
        bd_norm(x,&s->input);
        for (int j=0;j<1024;j++) x[j]/=1+expf(-x[j]);
        if (project(x,&s->wx,a) || project(h,&s->wr,b)) return 1;
        cf_sampler_gru(h,a,b,s->bx,s->br);
        memcpy(x,h,sizeof(x));
        bd_norm(x,&s->output);
        if (project(x,&s->out,delta)) return 1;
        float best=-INFINITY;
        for (int k=0;k<BD_K;k++) {
            Choice *p=&candidates.top[r][k];
            const unsigned short *w=(const unsigned short *)head->data+2048L*p->id;
            float score=p->score+cf_bf16_dot(delta,w,2048);
            if (score>best) { best=score; anchor=p->id; }
        }
        if (!isfinite(best)) return 1;
        ids[r]=anchor;
    }
    return 0;
}

static int bd_delta(Layer *l,DeltaState *state,int n,float *input,float *out) {
    BDLayer *p=l->bd;
    float *raw=l->attention->inputs.delta.qkvz,*z=raw+n*8192;
    // Packed projections and the read-only convolution can run back to
    // back. Worker scratch remains live through the next routing wait.
    l->mixer->tiled_qkv=p->packed[0];
    l->mixer->tiled_z=p->packed[1];
    l->mixer->async_qkv=p->packed[0]!=NULL;
    Projection ops[]={{input,p->attn,raw},{input,p->attn+1,z}};
    CudaOutput projection={p->attn[2].data,out,2048,4096};
    float *scales=NULL;
    AttentionLaunch *launch=NULL;
#ifdef __aarch64__
    scales=l->mixer->scales;
    launch=&l->attention->launch;
#endif
    return attention_inputs(l,n,input,ops,2) ||
           cuda_bd_delta(n,raw,z,state,p->filter,p->calibration,recurrent[l->number].norm,
                         scales,NULL,&projection,launch);
}

// Share the target's committed KV prefix. Only the unused tail receives
// temporary keys and values. The PLE history is small enough to copy.
int q_overtone_hidden(QState *s,int anchor,float *hidden) {
    int n=overtone.width;
    if (!n || !s || s->pos>q_context-n || !hidden || anchor<0 || anchor>=vocab_size) return 1;
    int tokens[Q_TILE]={anchor};
    float x[Q_TILE*8192],xn[Q_TILE*8192],out[Q_TILE*2048],injection[Q_TILE*4];
    CudaMixer mixer={NULL,NULL,NULL,xn,NULL,NULL};
    Layer l={NULL,0,&mixer,xn};
    ExpertWork next;
    l.attention=&decoder->attention;
    for (int i=0;i<10;i++) if (reserve(s->kv+i,s->pos+n)) return 1;
    if (embedding(&l,vocab_size,anchor,x) || embedding(&l,vocab_size,BD_MASK,x+8192)) return 1;
    for (int j=0;j<8192;j++) x[8192+j]+=overtone.offset[j%2048];
    for (int r=1;r<n;r++) {
        tokens[r]=BD_MASK;
        if (r>1) memcpy(x+r*8192,x+8192,8192*sizeof(float));
    }
    float *input=cuda_mixed_rows();
    int linear=0;
    for (int i=0;i<40;i++) {
        l.number=i;
        l.bd=overtone.layers+i;
        if (i==1) {
            QState copy;
            copy.pos=s->pos;
            memcpy(copy.previous,s->previous,sizeof(copy.previous));
            memcpy(copy.ple,s->ple,sizeof(copy.ple));
            if (ple(&l,&copy,tokens,n,x)) return 1;
        }
        if (mix_streams(n,&l,"attn",x,input,injection)) goto fail;
        if (i%4==3) {
            if (attention(n,&l,s->kv+i/4,s->pos,input,out)) goto fail;
        } else if (bd_delta(&l,s->delta+linear++,n,input,out)) goto fail;
#ifdef __aarch64__
        if (i%4!=3) mixer.block=out;  // bdlocal already transformed the scales.
        else residual(n,&mixer,x,out,injection);
#else
        if (cuda_worker_wait()) return 1;
        residual(n,&mixer,x,out,injection);
#endif
#ifdef __aarch64__
        l.queued=i>0 && i<39 ? &next : NULL;
#endif
        if (mix_streams(n,&l,"mlp",x,input,injection) || moe(n,&l,input,out)) goto fail;
        mixer.block=NULL;
        residual(n,i==0 || i==39 ? NULL : &mixer,x,out,injection);
    }
    return mix_streams(n-1,&l,NULL,x+8192,hidden,NULL);
fail:
    cuda_worker_wait();
    return 1;
}

// The optional trainable residual operates only on the masked rows.
// Its four FP32 projections and block width must match overtone_train.py.
enum { BD_RANK=64 };
static struct {
    TensorFile file;
    int rank;
    const float *matrix[4];
} refiner;

int q_overtone_refiner(const char *path,int width) {
    const char *names[]={"q","k","v","out"};
    if (tensor_open(&refiner.file,path,0) || refiner.file.count!=4) return 1;
    int rank=0;
    for (int i=0;i<4;i++) {
        char key[64];
        snprintf(key,sizeof(key),"overtone.refine.%d.%s",width,names[i]);
        Tensor t;
        if (tensor_get(&refiner.file,key,&t) || strcmp(t.dtype,"F32") ||
            t.rank!=2 || (unsigned long)t.data%4) return 1;
        if (!i) {
            if (t.shape[0]<4 || t.shape[0]>BD_RANK) return 1;
            rank=t.shape[0];
        }
        if (t.shape[i==3]!=rank || t.shape[i!=3]!=2048 || (rank&(rank-1))) return 1;
        const float *p=(const float *)t.data;
        for (int j=0;j<2048*rank;j++) if (!isfinite(p[j])) return 1;
        refiner.matrix[i]=p;
    }
    refiner.rank=rank;
    return 0;
}

static void bd_refine(float *x,int n) {
    float qkv[3][Q_TILE][BD_RANK];
    int d=refiner.rank;
    for (int i=0;i<3;i++) for (int j=0;j<d;j++) for (int r=0;r<n;r++)
        qkv[i][r][j]=cf_dot(x+r*2048,refiner.matrix[i]+j*2048,2048);
    float scale=1/sqrtf(d);
    for (int r=0;r<n;r++) {
        float logits[Q_TILE],high=-INFINITY,total=0,v[BD_RANK];
        for (int t=0;t<n;t++) {
            logits[t]=cf_dot(qkv[0][r],qkv[1][t],d)*scale;
            if (logits[t]>high) high=logits[t];
        }
        for (int t=0;t<n;t++) total+=logits[t]=expf(logits[t]-high);
        memcpy(v,qkv[2][r],d*sizeof(float));
        for (int t=0;t<n;t++) for (int j=0;j<d;j++)
            v[j]+=qkv[2][t][j]*(logits[t]/total);
        for (int j=0;j<2048;j++) x[r*2048+j]+=cf_dot(v,refiner.matrix[3]+j*d,d);
    }
}

int q_overtone_propose(QState *s,int anchor,int *ids,float *scores) {
    float hidden[Q_TILE*2048];
    int n=overtone.width-1;
    if (!ids || !scores || q_overtone_hidden(s,anchor,hidden)) return 1;
    if (refiner.rank) bd_refine(hidden,n);
    Tensor emb,head;
    const QVocab *selection=q_draft_vocab(s);
    if (q_shared_weights(&emb,&head) || q_project_head(selection,n,&head,hidden,scores,NULL,NULL)) return 1;
    return bd_sample(selection,anchor,n,hidden,scores,ids,&emb,&head);
}
