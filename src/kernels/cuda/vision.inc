// Fixed 336-pixel grid. Release the encoder and all patch activations
// before allocating the language model's cache on the same device.
typedef struct {
    float pixels[576*588],angles[576*128];
    float x[576*1536],h[576*1536],temp[576*1536],qkv[576*4608];
    float up[576*4096],gate[576*4096];
} VisionWork;

static void vision_linear(FlashState *s,const void *w,const float *x,float *y,const void *bias,
                          int rows,int cols,int count) {
    FAddr a[]={fg_weight(s,w),(FAddr)x,(FAddr)y,fg_weight(s,bias),rows,cols};
    fg_launch(s,VLINEAR,rows*count/512,128,a,sizeof(a));
}

static void vision_norm(FlashState *s,const void *w,const float *x,float *y) {
    FAddr a[]={(FAddr)x,fg_weight(s,w),(FAddr)y,1536,1536,fg_float(1e-5f)};
    fg_launch(s,FNORM,576,256,a,sizeof(a));
}

static void vision_vec(FlashState *s,float *x,float *y,int n,int op) {
    FAddr a[]={(FAddr)x,(FAddr)y,n,op,0,0,0};
    fg_launch(s,FVEC,n/256,256,a,sizeof(a));
}

int fg_vision(const FlashVision *v,const float *pixels,const float *angles,float *out) {
    FlashState state={0},*s=&state;
    s->model=&v->file;
    int bad=1;
    if (fg_open(s,sizeof(VisionWork),NULL)) goto done;
    VisionWork *w=(VisionWork *)s->w;
    s->gpu->graph.begin=NULL;
    if (check(upload((FAddr)w->pixels,pixels,sizeof(w->pixels)),"image input") ||
        check(upload((FAddr)w->angles,angles,sizeof(w->angles)),"image positions") ||
        check(sync_stream(NULL),"finish image upload")) goto done;
    FAddr patch[]={(FAddr)w->pixels,fg_weight(s,v->patch),fg_weight(s,v->temporal),
                   fg_weight(s,v->bias),(FAddr)w->x};
    fg_launch(s,VPATCH,576*1536/4,128,patch,sizeof(patch));
    vision_norm(s,v->norm,w->x,w->x);
    FAddr pos[]={(FAddr)w->x,fg_weight(s,v->positions),0,0};
    fg_launch(s,VGRID,576*6,256,pos,sizeof(pos));
    for (int l=0;l<24;l++) {
        const VisionLayer *b=v->layer+l;
        vision_norm(s,b->norm,w->x,w->h);
        vision_linear(s,b->qkv,w->h,w->qkv,NULL,4608,1536,576);
        FAddr rope[]={(FAddr)w->qkv,(FAddr)w->angles,0,1};
        fg_launch(s,VGRID,576*6,256,rope,sizeof(rope));
        FAddr att[]={(FAddr)w->qkv,(FAddr)w->h};
        fg_launch(s,VATTEND,576*3,128,att,sizeof(att));
        vision_linear(s,b->out,w->h,w->temp,NULL,1536,1536,576);
        vision_vec(s,w->x,w->temp,576*1536,0);
        vision_norm(s,b->ffn,w->x,w->h);
        vision_linear(s,b->gate,w->h,w->gate,NULL,4096,1536,576);
        vision_linear(s,b->up,w->h,w->up,NULL,4096,1536,576);
        vision_vec(s,w->gate,w->up,576*4096,1);
        vision_linear(s,b->down,w->gate,w->temp,NULL,1536,4096,576);
        vision_vec(s,w->x,w->temp,576*1536,0);
    }
    vision_norm(s,v->post,w->x,w->x);
    FAddr merge[]={(FAddr)w->x,0,(FAddr)w->temp,2};
    fg_launch(s,VGRID,576*6,256,merge,sizeof(merge));
    vision_linear(s,v->merge,w->temp,w->x,v->offset,4096,6144,144);
    vision_linear(s,v->fc,w->x,w->h,NULL,4096,4096,144);
    FAddr post[]={(FAddr)w->h,fg_weight(s,v->scale),fg_weight(s,v->shift)};
    fg_launch(s,VPOST,36,128,post,sizeof(post));
    vision_linear(s,v->gate,w->h,w->gate,NULL,13696,4096,144);
    vision_linear(s,v->up,w->h,w->up,NULL,13696,4096,144);
    vision_vec(s,w->gate,w->up,144*13696,1);
    vision_linear(s,v->down,w->gate,w->x,NULL,4096,13696,144);
    if (fg_finish(s,NULL) || fg_drain(s)) goto done;
    bad=check(s->gpu->read(out,(FAddr)w->x,144*4096*sizeof(float)),"read image embeddings");
done:
    fg_close(s);
    return bad;
}
