// Run the same GLM layers through the CPU and CUDA schedules. This test
// alone fences at layer boundaries to compare intermediate state.
#include "../src/kernels/cuda.c"
#include "../src/models/qwen4.h"
#include "../src/kernels/ggdot.h"
#include "../src/kernels/ggml.h"

typedef struct {
    float x[2048],prob[4];
    int ids[4];
} Block;
static Block ref[47];
static float max_error,max_prob;
static int swapped,skip;

static float relative(const float *a,const float *b,int n) {
    double sum=0,square=0;
    for (int i=0;i<n;i++) {
        double d=(double)a[i]-b[i];
        sum+=d*d;
        square+=(double)a[i]*a[i];
    }
    return sqrt(sum/(square+1e-20));
}

int flash_observe(FlashState *s,int l) {
    if (skip) return 0;
    Block *r=ref+l;
    FlashWork *w=s->w;
    if (!s->gpu) {
        memcpy(r->x,w->x,sizeof(r->x));
        if (l) {
            memcpy(r->prob,w->prob,sizeof(r->prob));
            memcpy(r->ids,w->ids,sizeof(r->ids));
        }
        return 0;
    }
    Block g;
    if (fg_finish(s,NULL) || fg_drain(s) ||
        s->gpu->read(g.x,(FAddr)w->x,sizeof(g.x))) return 1;
    float err=relative(r->x,g.x,2048);
    if (!(err<0.001f)) {
        fprintf(stderr,"Residual mismatch at layer %d (relative L2 %.6g)\n",l,err);
        return 1;
    }
    if (err>max_error) max_error=err;
    if (!l) return 0;
    if (s->gpu->read(g.prob,(FAddr)w->prob,sizeof(g.prob)) ||
        s->gpu->read(g.ids,(FAddr)w->ids,sizeof(g.ids))) return 1;
    for (int i=0;i<4;i++) {
        int j=0;
        while (j<4 && r->ids[j]!=g.ids[i]) j++;
        if (j==4) {
            fprintf(stderr,"Expert set mismatch at layer %d, ID %d\n",l,g.ids[i]);
            return 1;
        }
        swapped+=i!=j;
        float delta=fabs(g.prob[i]-r->prob[j]);
        if (!(delta<0.001f)) return 1;
        if (delta>max_prob) max_prob=delta;
    }
    return 0;
}

// Compare all stored keys including the first split-attention tile,
// its graph replay and the continuation immediately after a tile.
static int tile_parity(FlashState *parent) {
    const Flash *m=parent->model;
    FlashState serial={0},batch={0};
    serial.model=batch.model=m;
    serial.cap=batch.cap=17;
    size_t cache=flash_cache(m->shape,17),bytes=sizeof(FlashWork)+cache;
    size_t row=m->shape->vocab*sizeof(float);
    int input[]={154822,154824,154827,2507,504,220,16,311,220,20,1667,75994,13,154828,154842,16,11};
    int a,b,bad=1;
    unsigned char *x=malloc(cache),*y=malloc(cache);
    if (!x || !y || fg_open(&serial,bytes,parent) || fg_open(&batch,bytes,parent)) goto done;
    if (!flash_can_tile(&batch)) { bad=0; goto done; }
    skip=1;
    for (int i=0;i<16;i++) if (flash_step(&serial,input[i],NULL)) goto done;
    if (flash_step(&serial,input[16],&a)) goto done;
    for (int i=0;i<16;i+=4) if (flash_prompt4(&batch,input+i)) goto done;
    if (flash_step(&batch,input[16],&b) || a!=b) goto done;
    if (serial.gpu->read(x,(FAddr)serial.w->cache,cache) ||
        batch.gpu->read(y,(FAddr)batch.w->cache,cache) || memcmp(x,y,cache)) {
        fprintf(stderr,"GLM prompt cache changed across four-row tiles\n");
        goto done;
    }
    if (serial.gpu->read(x,(FAddr)serial.w->logits,row) ||
        batch.gpu->read(y,(FAddr)batch.w->logits,row) || memcmp(x,y,row)) goto done;
    puts("GLM tiled and serial CUDA caches and next logits match exactly");
    if (flash_can_verify(&batch)) {
        // Force two consecutive verification tiles, then reject rows
        // and overwrite the speculative tail with a different token.
        batch.pos=serial.pos=8;
        int prediction[4];
        for (int i=8;i<16;i+=4) {
            if (flash_verify4(&batch,input+i,prediction)) goto done;
            for (int j=0;j<4;j++) {
                if (flash_step(&serial,input[i+j],&a) || a!=prediction[j] ||
                    serial.gpu->read(x,(FAddr)serial.w->logits,row) ||
                    batch.gpu->read(y,(FAddr)(batch.partial+j*m->shape->vocab),row) ||
                    memcmp(x,y,row)) goto done;
            }
        }
        // Hold one history fixed and recompute the other from the anchor.
        batch.pos=13;
        serial.pos=12;
        if (flash_step(&serial,input[12],NULL)) goto done;
        for (int i=13;i<17;i++) {
            if (flash_step(&serial,input[16-i],&a) ||
                flash_step(&batch,input[16-i],&b) || a!=b) goto done;
        }
        if (serial.gpu->read(x,(FAddr)serial.w->cache,cache) ||
            batch.gpu->read(y,(FAddr)batch.w->cache,cache) || memcmp(x,y,cache)) goto done;
        puts("GLM four-row verification logits, replay and rollback match serial CUDA");
    }
    bad=0;
done:
    fg_close(&batch);
    fg_close(&serial);
    free(x);
    free(y);
    return bad;
}

static int dense_parity(Flash *m) {
    FlashState serial={0},batch={0};
    serial.model=batch.model=m;
    serial.cap=batch.cap=41;
    size_t cache=flash_cache(m->shape,41),bytes=sizeof(FlashWork)+cache;
    size_t row=m->shape->vocab*sizeof(float);
    int a,b,bad=1;
    unsigned char *x=malloc(cache+row),*y=malloc(cache+row);
    skip=1;
    if (!x || !y || fg_open(&serial,bytes,NULL) || fg_open(&batch,bytes,&serial)) goto done;
    int hybrid=m->shape->family==FLASH_HYBRID;
    if (hybrid) {
        if (flash_can_verify(&batch)) goto done;
        fg_snapshots(&batch,3*flash_cache(m->shape,0));
    }
    if (!flash_can_verify(&batch)) goto done;
    // Visit every recurrent bank, interleave single steps and wrap back
    // to bank zero before comparing the entire cache at the end.
    int prefix[]={1,2,3,2};
    int tile=0;
    while (batch.pos<40) {
        int i=batch.pos;
        if (hybrid && i==1) {
            for (int j=0;j<4;j++)
                if (flash_step(&serial,115+j,&a) || flash_step(&batch,115+j,&b) || a!=b) goto done;
            continue;
        }
        int used=hybrid && tile<4 ? prefix[tile] : 4;
        tile++;
        int input[]={20+i,51+i,18+i,7+i},prediction[4];
        batch.sampling=tile%2;
        float tile_hidden[4*8192],hidden[8192];
        if (flash_verify4(&batch,input,prediction) || flash_hidden(&batch,tile_hidden,4) ||
            !flash_hidden(&batch,tile_hidden,2)) goto done;
        for (int j=0;j<used;j++) {
            if (flash_step(&serial,input[j],&a) || flash_hidden(&serial,hidden,1) ||
                memcmp(hidden,tile_hidden+j*m->shape->width,m->shape->width*sizeof(float)) ||
                (!batch.sampling && a!=prediction[j]) ||
                serial.gpu->read(x,(FAddr)serial.w->logits,row) ||
                batch.gpu->read(y,(FAddr)(batch.partial+j*m->shape->vocab),row) ||
                memcmp(x,y,row) || (batch.sampling && memcmp(x,batch.tile_scores+j*m->shape->vocab,row))) {
                fprintf(stderr,"Verification mismatch at %d\n",i+j);
                goto done;
            }
        }
        batch.sampling=0;
        flash_commit4(&batch,used);
        if (serial.pos!=batch.pos) goto done;
    }
    if (batch.bank) goto done;
    if (!hybrid) batch.pos=serial.pos=37;
    for (int i=batch.pos;i<41;i++)
        if (flash_step(&serial,103+i,&a) || flash_step(&batch,103+i,&b) || a!=b) goto done;
    if (serial.gpu->read(x,(FAddr)serial.w->cache,cache) ||
        batch.gpu->read(y,(FAddr)batch.w->cache,cache) || memcmp(x,y,cache)) goto done;
    printf("%s four-row CUDA logits, graph replay and rollback match serial CUDA\n",m->shape->name);
    bad=0;
done:
    fg_close(&batch);
    fg_close(&serial);
    free(x);
    free(y);
    return bad;
}

// Exercise the host verifier against the one-position reference, including
// the full logits on sampled tiles and a mismatch before the next tile.
static int host_parity(Flash *m) {
    FlashState serial={0},batch={0};
    serial.model=batch.model=m;
    serial.cap=batch.cap=17;
    size_t cache=flash_cache(m->shape,17),bytes=sizeof(FlashWork)+cache;
    size_t n=m->shape->vocab;
    int bad=1;
    q_threads(8);
    skip=1;
    serial.w=calloc(1,bytes);
    batch.w=calloc(1,bytes);
    batch.partial=malloc((n>65536 ? 4*n : 262144)*sizeof(float));
    batch.tile_scores=batch.partial;
    if (m->shape->family==FLASH_HYBRID) batch.snapshots=malloc(3*flash_cache(m->shape,0));
    if (!serial.w || !batch.w || !flash_can_verify(&batch)) goto done;
    int prompt[]={35,16,19,32};
    if (!flash_can_tile(&batch) || flash_prompt4(&batch,prompt)) goto done;
    for (int i=0;i<4;i++) if (flash_step(&serial,prompt[i],NULL)) goto done;
    int used[]={1,3,4,4};
    for (int i=0;i<4;i++) {
        int input[]={20+i,51+i,18+i,7+i},prediction[4];
        batch.sampling=i%2;
        float tile_hidden[4*8192],hidden[8192];
        if (flash_verify4(&batch,input,prediction) || flash_hidden(&batch,tile_hidden,4) ||
            !flash_hidden(&batch,tile_hidden,2)) goto done;
        for (int j=0;j<used[i];j++) {
            int best;
            if (flash_step(&serial,input[j],&best) || flash_hidden(&serial,hidden,1) ||
                memcmp(hidden,tile_hidden+j*m->shape->width,m->shape->width*sizeof(float)) ||
                (batch.sampling ? memcmp(serial.w->logits,batch.tile_scores+j*n,n*sizeof(float))
                                : best!=prediction[j])) {
                fprintf(stderr,"CPU verification mismatch in tile %d at row %d\n",i,j);
                goto done;
            }
        }
        flash_commit4(&batch,used[i]);
        if (batch.pos!=serial.pos) goto done;
    }
    int a,b;
    batch.sampling=0;
    if (!flash_prompt4(&batch,prompt) || batch.bank || flash_step(&serial,87,&a) || flash_step(&batch,87,&b) || a!=b ||
        memcmp(serial.w->cache,batch.w->cache,cache)) goto done;
    printf("%s four-row CPU logits, greedy choices, rollback and KV match serial CPU\n",m->shape->name);
    bad=0;
done:
    free(batch.snapshots);
    free(batch.partial);
    free(batch.w);
    free(serial.w);
    return bad;
}

// A small residual width keeps the fixture cheap. Retain the full 48
// delta heads, 16,384 fused QKV/gate rows, and interleaved attention gate.
// Share immutable random coefficients between the synthetic projections.
static FlashMatrix view(float *data,int cols,int rows) {
    FlashMatrix m={(const unsigned char *)data,0,cols,rows,1,4*cols};
    return m;
}

static int fused_parity(int host) {
    Flash m={0};
    FlashShape shape={"qwen35","Fused Qwen3.5","qwen35",FLASH_HYBRID,
                      4,128,256,24,4,256,64,8192,8191,1e7f,1e-6f,0};
    m.shape=&shape;
    int size=16384*128;
    m.size=(size+512)*sizeof(float);
    float *data=malloc(m.size);
    if (!data) return 1;
    m.map=data;
    unsigned seed=17;
    for (int i=0;i<size;i++) {
        seed=1664525u*seed+1013904223u;
        data[i]=((int)(seed>>24)-128)/4096.f;
    }
    float *norm=data+size;
    for (int i=0;i<512;i++) norm[i]=i<256 ? 1.f : -1.f;
    m.embed=m.out=view(data,128,8192);
    m.final=view(norm,128,1);
    for (int i=0;i<4;i++) {
        FlashLayer *b=m.layer+i;
        b->norm=b->ffn=m.final;
        b->gate=b->up=view(data,128,256);
        b->down=view(data,256,128);
        b->o=view(data,6144,128);
        if (i<3) {
            b->q=view(data,128,16384);
            b->beta=view(data,128,96);
            b->conv=view(data,4,10240);
            b->dt=view(data,48,1);
            b->decay=view(norm+256,48,1);
            b->qn=m.final;
        } else {
            b->q=view(data,128,12288);
            b->k=b->v=view(data,128,1024);
            b->qn=b->kn=view(norm,256,1);
        }
    }
    int bad=host ? host_parity(&m) : dense_parity(&m);
    free(data);
    return bad;
}

static int binary_dot(void) {
    unsigned char w[36];
    float x[256],row[256],table[1024];
    for (int i=0;i<256;i++) x[i]=(i%31-15)/16.f;
    gg_q1_table(x,256,table);
    for (int code=0;code<256;code++) {
        memset(w,code,sizeof(w));
        w[0]=w[18]=0; w[1]=60; w[19]=56;
        if (gg_unpack(w,GG_Q1_0,row,256)) return 1;
        float want=0;
        for (int i=0;i<256;i++) want+=row[i]*x[i];
        if (gg_q1_dot(w,256,table)!=want) return 1;
    }
    return 0;
}

// Exercise unaligned packed rows, all two-bit codes and both tile sizes.
// Keep sentinel values on either side of each worker's output slice.
static int ternary_dot(void) {
    enum { cols=2048, rows=7 };
    unsigned char data[rows*cols/4+1];
    signed char q[4*cols+1];
    float out[4*rows],scale[]={0.125f,0.003f,-0.5f,1.f};
    for (int i=0;i<rows*cols/4+1;i++) data[i]=(i*73+i/256*11)&255;
    for (int i=0;i<4*cols+1;i++) q[i]=((i*97+i/163*31)&255)-128;
    for (int n=1;n<=4;n+=3) {
        for (int i=0;i<4*rows;i++) out[i]=-77.f;
        gg_ternary(data+1+cols/4,q+1,out+1,scale,cols,rows,rows-2,n);
        for (int t=0;t<4;t++) for (int i=0;i<rows;i++) {
            float want=-77.f;
            if (t<n && i && i<rows-1) {
                int sum=0;
                for (int j=0;j<cols;j++) {
                    int bits=data[1+i*cols/4+(j/128)*32+j%32];
                    int code=(bits>>(6-2*((j/32)%4)))&3;
                    sum+=q[1+t*cols+j]*(code-1);
                }
                want=sum*scale[t];
            }
            if (out[t*rows+i]!=want) return 1;
        }
    }
    return 0;
}

// Compare all finite bit patterns, including signed zeros and subnormals.
static int expand_half(void) {
    unsigned char src[513];
    float have[256],want[256];
    for (int bf=0;bf<=1;bf++) {
        for (int base=0;base<65536;base+=256) {
            for (int i=0;i<256;i++) {
                src[1+2*i]=i;
                src[2+2*i]=base>>8;
            }
            if (!gg_f16_expand(src+1,have,256,bf)) break;
            if (gg_unpack(src+1,bf ? GG_BF16 : GG_F16,want,256)) return 1;
            for (int i=0;i<256;i++) {
                if (want[i]!=want[i]) {
                    if (have[i]==have[i]) return 1;
                } else if (memcmp(have+i,want+i,sizeof(float))) return 1;
            }
        }
    }
    return 0;
}

#if defined(__APPLE__) || defined(__CF_TARGET_DARWIN__)
#include <dlfcn.h>
// Compare a full prompt tile against the CPU at a real prediction
// boundary, then exercise the Metal rollback banks against serial Metal.
static int metal_parity(Flash *m) {
    void *lib=dlopen("build/flash-metal.dylib",RTLD_NOW);
    const FlashMetal *(*open_metal)(const Flash *)=lib ? dlsym(lib,"flash_metal_open_v9") : NULL;
    if (!open_metal || m->shape->family!=FLASH_HYBRID || m->shape->heads!=16) return 1;
    const FlashMetal *api=open_metal(m);
    if (!api) return 1;
    FlashState serial={0},batch={0};
    serial.model=batch.model=m;
    serial.cap=batch.cap=524;
    int bad=1, n=m->shape->vocab;
    size_t bytes=sizeof(FlashWork)+flash_cache(m->shape,batch.cap);
    skip=1;
    q_threads(8);
    serial.w=calloc(1,bytes);
    // Keep serial Metal on the host staging path. Run the batch and
    // rollback through the shared workspace used by real sessions.
    long bank=flash_cache(m->shape,0);
    batch.w=api->workspace(bytes+4*bank,&batch.metal_workspace);
    if (!batch.w) goto done;
    batch.metal=api;
    batch.linear=api->project;
    int input[]={248045,872,198,1548,248046,198,248045,77091,198,20,51,18,
                 872,198,1548,248046,198,248045,77091,198,20,51,18,21};
    int a,b;
    batch.history_state=(float *)((char *)batch.w+bytes);
    if (!serial.w ||
        flash_metal_prefill(&batch,input,8,&b,5)) goto done;
    for (int i=0;i<8;i++) if (flash_step(&serial,input[i],i==7 ? &a : NULL)) goto done;
    float error=relative(serial.w->logits,batch.w->logits,n);
    printf("%s CPU/Metal logits relative L2 %.6g, winners %d/%d\n",m->shape->name,error,a,b);
    if (a!=b || !(error<0.001f)) goto done;
    serial.metal=api;
    serial.linear=api->project;
    serial.pos=0;
    for (int i=0;i<8;i++) if (flash_step(&serial,input[i],i==7 ? &a : NULL)) goto done;
    error=relative(serial.w->logits,batch.w->logits,n);
    printf("Metal eight-row vs serial logits relative L2 %.6g, winners %d/%d\n",error,a,b);
    if (a!=b || !(error<0.001f)) goto done;
    // Check padded and overlapping matrix fragments against smaller
    // batches from the same recurrent checkpoint.
    batch.partial=batch.tile_scores=malloc(4*n*sizeof(float));
    if (!batch.tile_scores) goto done;
    batch.history_pos=5;
    for (int rows=5;rows<=12;rows++) {
        batch.pos=5;
        if (flash_metal_prefill(&batch,input+5,rows,&b,0) || batch.pos!=5+rows) goto done;
        memcpy(batch.tile_scores,batch.w->logits,n*sizeof(float));
        batch.pos=5;
        int split;
        while (5+rows-batch.pos>4)
            if (flash_metal_prefill(&batch,input+batch.pos,4,NULL,0)) goto done;
        if (flash_metal_prefill(&batch,input+batch.pos,5+rows-batch.pos,&split,0) || split!=b ||
            !(relative(batch.tile_scores,batch.w->logits,n)<0.001f)) goto done;
    }
    // Restore a chat boundary inside the tile and replay only its tail.
    batch.pos=batch.history_pos=5;
    if (flash_metal_prefill(&batch,input+5,3,&b,0) || a!=b ||
        !(relative(serial.w->logits,batch.w->logits,n)<0.001f)) goto done;
    batch.snapshots=(float *)((char *)batch.history_state+bank);
    // Replay the same four rows from the saved checkpoint. Sampling
    // still needs full logits when the session enables device selection.
    int picked[4],reference[4];
    batch.metal_pick=1;
    batch.pos=5;
    if (flash_verify4(&batch,input+5,picked)) goto done;
    batch.pos=5;
    batch.sampling=1;
    if (flash_verify4(&batch,input+5,reference)) goto done;
    for (int i=0;i<4;i++) {
        float *row=batch.tile_scores+i*n;
        int winner=0;
        for (int j=1;j<n;j++) if (row[j]>row[winner]) winner=j;
        if (picked[i]!=winner) goto done;
    }
    batch.pos=5;
    batch.sampling=0;
    if (flash_metal_prefill(&batch,input+5,3,&b,0) || a!=b) goto done;
    batch.metal_pick=0;
    batch.sampling=1;
    if (!flash_can_verify(&batch)) goto done;
    for (int used=1;used<=4;used++) {
        int predictions[4];
        if (flash_verify4(&batch,input+used,predictions)) goto done;
        for (int i=0;i<used;i++) {
            if (flash_step(&serial,input[used+i],&a)) goto done;
            float *row=batch.tile_scores+i*n;
            error=relative(serial.w->logits,row,n);
            b=0;
            for (int j=1;j<n;j++) if (row[j]>row[b]) b=j;
            if (!(error<0.001f) || a!=b) {
                fprintf(stderr,"Metal rollback %d row %d relative L2 %.6g winners %d/%d\n",used,i,error,a,b);
                goto done;
            }
        }
        flash_commit4(&batch,used);
    }
    // Continue after rollback across the host attention pool threshold,
    // then compare a normal single-token decode and its adapter input.
    batch.sampling=0;
    for (int tile=0;tile<2;tile++) {
        int rows=tile ? 21 : FLASH_METAL_ROWS;
        if (flash_metal_prefill(&batch,input,rows,&b,0)) goto done;
        for (int i=0;i<rows;i++) if (flash_step(&serial,input[i],i==rows-1 ? &a : NULL)) goto done;
        if (a!=b || !(relative(serial.w->logits,batch.w->logits,n)<0.001f)) goto done;
    }
    if (flash_step(&batch,input[3],&b) || flash_step(&serial,input[3],&a) || a!=b ||
        !(relative(serial.w->logits,batch.w->logits,n)<0.001f) ||
        !(relative(serial.w->h,batch.w->h,m->shape->width)<0.001f)) goto done;
    // Repeat the existing KV rows to exercise a long, uneven scan
    // without evaluating another 450 tokens on the serial path.
    unsigned short *kv=batch.w->cache,*ref=serial.w->cache;
    int width=2*m->shape->kv*m->shape->head;
    for (int l=0;l<32;l++) {
        const FlashLayer *layer=m->layer+l;
        if (layer->conv.data) {
            int words=2*(3*layer->conv.rows+layer->decay.cols*128*128);
            kv+=words;
            ref+=words;
            continue;
        }
        for (int t=batch.pos;t<batch.cap-1;t++) {
            memcpy(kv+t*width,kv+(t%batch.pos)*width,width*sizeof(*kv));
            memcpy(ref+t*width,ref+(t%serial.pos)*width,width*sizeof(*ref));
        }
        kv+=batch.cap*width;
        ref+=serial.cap*width;
    }
    batch.pos=serial.pos=batch.cap-1;
    if (flash_step(&batch,input[4],&b) || flash_step(&serial,input[4],&a) || a!=b ||
        !(relative(serial.w->logits,batch.w->logits,n)<0.001f)) goto done;
    puts("Metal prompt, sampling, rollback and decode match serial Metal");
    bad=0;
done:
    api->release(batch.metal_workspace);
    api->close();
    free(batch.partial);
    free(serial.w);
    return bad;
}
#endif

int main(int argc,char **argv) {
    if (binary_dot() || ternary_dot() || expand_half()) return 1;
    Flash m;
#if defined(__APPLE__) || defined(__CF_TARGET_DARWIN__)
    if (argc==3 && !strcmp(argv[1],"--metal")) {
        if (flash_open(&m,argv[2])) return 1;
        int rc=metal_parity(&m);
        flash_close(&m);
        return rc;
    }
#endif
    int host=argc==3 && !strcmp(argv[1],"--cpu");
    if (host) { argc--; argv++; }
    if (argc==2 && !strcmp(argv[1],"--fused")) return fused_parity(host);
    if (argc!=2 || flash_open(&m,argv[1])) return 1;
    int bad=1;
    FlashState cpu={0},gpu={0};
    float *scores=NULL;
    if (host) { bad=host_parity(&m); goto done; }
    if (m.shape->family!=FLASH_GLM) { bad=dense_parity(&m); goto done; }
    cpu.model=gpu.model=&m;
    cpu.cap=gpu.cap=2;
    long bytes=sizeof(FlashWork)+flash_cache(m.shape,2);
    q_threads(8);
    cpu.w=calloc(1,bytes);
    scores=malloc(m.shape->vocab*sizeof(float));
    if (!cpu.w || !scores || fg_open(&gpu,bytes,NULL)) goto done;
    int prompt[]={154822,154824};
    for (int i=0;i<2;i++) {
        int a,b;
        size_t size=m.shape->vocab*sizeof(float);
        if (flash_step(&cpu,prompt[i],&a) || flash_step(&gpu,prompt[i],&b) ||
            gpu.gpu->read(scores,(FAddr)gpu.w->logits,size)) goto done;
        float logits=relative(cpu.w->logits,scores,m.shape->vocab);
        printf("position %d residual %.6g probability %.6g logits %.6g reordered %d argmax %d/%d\n",
               i,max_error,max_prob,logits,swapped,a,b);
        if (!(logits<0.001f) || a!=b) goto done;
        // Replay the same cache position through the sampling graph.
        // It must deliver exactly the logits used by the greedy graph.
        gpu.pos=i;
        gpu.sampling=1;
        if (flash_step(&gpu,prompt[i],&b) || memcmp(fg_scores(&gpu),scores,size)) goto done;
        gpu.sampling=0;
    }
    bad=tile_parity(&gpu);
done:
    fg_close(&gpu);
    free(cpu.w);
    free(scores);
    flash_close(&m);
    return bad;
}
