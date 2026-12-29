// Exercise the embedded kernels without allocating a 31B checkpoint.
// Use the driver helpers directly so every intermediate stays observable.
#include "../src/kernels/cuda.c"
#include "../src/kernels/dense.h"
#include "../src/kernels/ggml.h"
#include "../src/models/gemma4.h"

typedef struct {
    unsigned long args[8];
    G4Control control;
    float logits[G4_BATCH*G4_VOCAB];
    unsigned packed[G4_WIDE*G4_FF/2];
    unsigned char weights[64*G4_FF/256*210];
    float x[G4_WIDE*G4_FF], y[G4_WIDE*G4_FF+1], w[G4_D], scale;
    float q[3*32*512], k[G4_RING*4096], v[G4_RING*4096];
    float partial[32*32*514];
    float angle[3*512], qn[512], kn[512];
} Data;
static Data *cpu,*gpu;
#define ADDR(field) ((unsigned long)(gpu->field))
#define RUN(fn,blocks,threads,...) do { \
    unsigned long args[8]={__VA_ARGS__}; \
    memcpy(cpu->args,args,sizeof(args)); \
    if (enqueue(fn,gpu->args,blocks,threads,WORKER_STREAM) || \
        check(sync_stream(WORKER_STREAM),"Gemma test")) return 1; \
} while (0)

static int compare(float actual,float ref,int i) {
    if (fabs(actual-ref)<=5e-5*(1+fabs(ref))) return 0;
    fprintf(stderr,"Mismatch at %d: GPU %.9g, CPU %.9g\n",i,actual,ref);
    return 1;
}

// Exercise the separate-memory path even on a coherent GPU. A Q6_K
// row straddles the last upload boundary and ends at the file limit.
static int uploaded_row(void *fn,unsigned long weights) {
    RUN(fn,1,128,weights,ADDR(x),ADDR(y),1,256,1);
    return compare(cpu->y[0],-32.0f,0);
}

static int separate_memory(void *fn) {
    size_t offset=32*1024*1024-194, size=offset+210;
    unsigned long address;
    unsigned char *file=calloc(1,size);
    if (!file) return 1;
    file[offset+192]=1;
    file[offset+209]=0x3c; // FP16 1.0
    memset(cpu->x,0,256*sizeof(float));
    cpu->x[0]=1;
    int bad=check(alloc_device(&address,size),"test weight allocation");
    if (!bad) {
        bad=g4_upload(address,file,size) || uploaded_row(fn,address+offset);
        if (check(free_device(address),"free test weights")) bad=1;
    }
    free(file);
    return bad;
}

static int projection(void *fn,void *mv,void *pack,void *mma,void *wide,void *call,int type,int cols) {
    int rows=8, bytes=gg_row_bytes(type,256), stride=gg_row_bytes(type,cols);
    for (int i=0;i<64*stride;i++) cpu->weights[i]=i*79+i/11;
    for (int i=0;i<64*stride;i+=bytes) {
        unsigned char *p=cpu->weights+i;
        if (type==GG_Q4_K) { p[1]=0x08; p[3]=0x10; }
        else p[209]=0x84;
    }
    for (int i=0;i<G4_WIDE*cols;i++) cpu->x[i]=(i%37-18)/64.0f;
    // Every extra row must match separate 32-row projection launches,
    // including the partial final fragment. Check the first unused word.
    if (wide) {
        float ref[64*G4_WIDE];
        RUN(pack,6*(cols/16),128,ADDR(x),ADDR(packed),cols,G4_WIDE);
        for (int t=0;t<G4_WIDE;t+=G4_TILE) {
            RUN(mma,2,128,ADDR(weights),ADDR(packed)+t*cols*2,ADDR(y),64,cols,G4_TILE);
            memcpy(ref+t*64,cpu->y,G4_TILE*64*sizeof(float));
        }
        for (int n=G4_TILE+1;n<=G4_WIDE;n++) {
            memset(cpu->y,0xff,n*64*sizeof(float));
            cpu->y[n*64]=73;
            if (n>G4_BATCH) {
                RUN(call,2,64,ADDR(weights),ADDR(packed),ADDR(y),64,cols,n);
            } else {
                RUN(wide,1,128,ADDR(weights),ADDR(packed),ADDR(y),64,cols,n);
            }
            if (memcmp(ref,cpu->y,n*64*sizeof(float)) || cpu->y[n*64]!=73) {
                fprintf(stderr,"Wide MMA mismatch for type %d cols=%d n=%d\n",type,cols,n);
                return 1;
            }
        }
    }
    float decoded[G4_FF],ref[8*G4_TILE];
    for (int r=0;r<rows;r++) {
        if (gg_unpack(cpu->weights+r*stride,type,decoded,cols)) return 1;
        for (int t=0;t<G4_TILE;t++) {
            double sum=0;
            for (int j=0;j<cols;j++) sum+=(double)decoded[j]*cpu->x[t*cols+j];
            ref[t*rows+r]=sum;
        }
    }
    for (int n=1;n<=G4_TILE;n++) {
        cpu->y[n*rows]=73;
        RUN(fn,(rows*((n+3)/4)+3)/4,128,ADDR(weights),ADDR(x),ADDR(y),rows,cols,n);
        for (int i=0;i<n*rows;i++) if (compare(cpu->y[i],ref[i],i)) return 1;
        if (cpu->y[n*rows]!=73) return 1;
        if (n==1) {
            float expected[8];
            memcpy(expected,cpu->y,sizeof(expected));
            memset(cpu->y,0,sizeof(expected));
            RUN(mv,(rows+3)/4,128,ADDR(weights),ADDR(x),ADDR(y),rows,cols,n);
            if (memcmp(expected,cpu->y,sizeof(expected)) || cpu->y[rows]!=73) {
                fprintf(stderr,"Decode differs from projection for type %d cols=%d\n",type,cols);
                return 1;
            }
        }
        if (!mma) continue;
        int tiles=(n+15)/16;
        RUN(pack,tiles*(cols/16),128,ADDR(x),ADDR(packed),cols,n);
        RUN(mma,1,32,ADDR(weights),ADDR(packed),ADDR(y),rows,cols,n);
        for (int i=0;i<n*rows;i++) {
            if (!(fabs(cpu->y[i]-ref[i])<=0.003*(1+fabs(ref[i])))) {
                fprintf(stderr,"MMA %d cols=%d n=%d at %d: %.9g != %.9g\n",type,cols,n,i,cpu->y[i],ref[i]);
                return 1;
            }
        }
        if (cpu->y[n*rows]!=73) return 1;
        if (n==32) {
            // The second accumulator must round just like the first.
            float full[32*8];
            memcpy(full,cpu->y,sizeof(full));
            for (int t=0;t<32;t+=16) {
                RUN(mma,1,32,ADDR(weights),ADDR(packed)+t*cols*2,ADDR(y),rows,cols,16);
                if (memcmp(full+t*rows,cpu->y,16*rows*sizeof(float))) {
                    fprintf(stderr,"MMA halves differ for type %d cols=%d at %d\n",type,cols,t);
                    return 1;
                }
            }
        }
    }
    return 0;
}

// Feed distinct embedding and hidden vectors into the Chapel projection.
// Both halves of each BF16 weight row contribute to the same output.
static int assistant_input(void *join) {
    unsigned short *w=(unsigned short *)cpu->weights;
    for (int i=0;i<G4_D;i++) {
        cpu->x[i]=(i%7-3)*0.25f;
        cpu->w[i]=(i%5-2)*0.5f;
    }
    float expected[4];
    for (int r=0;r<4;r++) {
        float total=0;
        for (int i=0;i<G4_D;i++) {
            int a=(i+r)%7==0,b=(i+r)%5==0;
            w[(2*r)*G4_D+i]=a ? 0x3f80 : 0;
            w[(2*r+1)*G4_D+i]=b ? 0xc000 : 0;
            total+=a*cpu->x[i]-2*b*cpu->w[i];
        }
        expected[r]=total;
    }
    cpu->y[4]=73;
    RUN(join,1,128,ADDR(x),ADDR(w),ADDR(weights),ADDR(y),4,G4_D);
    return memcmp(expected,cpu->y,sizeof(expected)) || cpu->y[4]!=73;
}

static int vocabulary(void *top) {
    G4Cuda g={0};
    g.host=&cpu->control;
    g.device=&gpu->control;
    g.top=top;
    int winners[G4_BATCH+1];
    memset(cpu->logits,0,sizeof(cpu->logits));
    for (int i=0;i<G4_BATCH;i++) {
        cpu->logits[i*G4_VOCAB+1000*i]=5;
        cpu->logits[i*G4_VOCAB+G4_VOCAB-1]=5;
    }
    for (int n=1;n<=G4_BATCH;n++) {
        winners[n]=-1;
        g.used=0;
        if (g4_peaks(&g,gpu->logits,n) || check(sync_stream(WORKER_STREAM),"Gemma peaks") ||
            g4_winners(g.host,winners,n) || winners[n]!=-1) return 1;
        for (int i=0;i<n;i++) if (winners[i]!=1000*i) return 1;
    }
    cpu->logits[sizeof(cpu->logits)/sizeof(float)-1]=1e30f;
    g.used=0;
    return g4_peaks(&g,gpu->logits,G4_BATCH) || check(sync_stream(WORKER_STREAM),"Gemma invalid score") ||
           !g4_winners(g.host,winners,G4_BATCH);
}

static int activity(void) {
    void *fn;
    if (LOAD_KERNEL(fn,g4energy)) return 1;
    for (int j=0;j<G4_FF;j++) {
        cpu->y[j]=1;
        for (int r=0;r<3;r++) cpu->x[r*G4_FF+j]=(j%11-5)*(r+1);
    }
    RUN(fn,G4_FF/256,256,ADDR(x),ADDR(y),G4_FF,3);
    RUN(fn,G4_FF/256,256,ADDR(x),ADDR(y),G4_FF,1);
    for (int j=0;j<G4_FF;j++) {
        float v=cpu->x[j];
        if (cpu->y[j]!=1+15*v*v) return 1;
    }
    return 0;
}

static int dense_rows(void *norm,void *act) {
    float row[G4_D];
    for (int i=0;i<G4_D;i++) cpu->w[i]=(i%17-8)/9.0f;
    for (int i=0;i<2*G4_D;i++) cpu->x[i]=(i%23-11)*0.25f;
    cpu->scale=0.75f;
    RUN(norm,2,256,ADDR(x),ADDR(w),ADDR(y),G4_D,0,0);
    for (int r=0;r<2;r++) {
        cf_rms_row(cpu->x+r*G4_D,cpu->w,row,G4_D,1e-6f);
        for (int i=0;i<G4_D;i++) if (compare(cpu->y[r*G4_D+i],row[i],i)) return 1;
    }
    RUN(norm,2,256,ADDR(x),ADDR(w),ADDR(y),G4_D,1,(unsigned long)&gpu->scale);
    for (int r=0;r<2;r++) {
        cf_rms_row(cpu->x+r*G4_D,cpu->w,row,G4_D,1e-6f);
        for (int i=0;i<G4_D;i++) if (compare(cpu->y[r*G4_D+i],1.5f*row[i],i)) return 1;
    }
    memcpy(row,cpu->x,sizeof(row));
    cf_geglu(row,cpu->y,G4_D);
    RUN(act,G4_D/256,256,ADDR(x),ADDR(y),G4_D);
    for (int i=0;i<G4_D;i++) if (compare(cpu->x[i],row[i],i)) return 1;
    return 0;
}

static int heads(void *rope,void *attend,void *merge,int width,int pos,int n) {
    int kv=width==256 ? 4096 : 2048;
    int cap=width==256 ? G4_RING : 4096;
    int slot=pos%cap;
    float ones[512],ref[512],scores[4096];
    for (int i=0;i<width;i++) {
        cpu->qn[i]=(i%19-9)/32.0f;
        cpu->kn[i]=(i%13-6)/16.0f;
        ones[i]=1;
    }
    for (int i=0;i<n*width;i++) cpu->angle[i]=sin(i*0.2);
    for (int i=0;i<n*32*width;i++) cpu->q[i]=(i%67-33)*0.0625f;
    for (int i=0;i<cap*kv;i++) {
        cpu->k[i]=(i%41-20)/32.0f;
        cpu->v[i]=width==512 && i>=pos*kv ? NAN : (i%53-26)/32.0f;
    }
    // Poison the oldest excluded local position, or one future global row.
    if (width==256 && pos>=G4_WINDOW) {
        int excluded=(pos-G4_WINDOW)%cap;
        for (int i=0;i<kv;i++) cpu->k[excluded*kv+i]=cpu->v[excluded*kv+i]=NAN;
    }
    RUN(rope,n*(32+kv/width),width/2,ADDR(q),ADDR(k+slot*kv),ADDR(v+slot*kv),
        ADDR(qn),ADDR(kn),ADDR(angle),width,kv);
    for (int r=0;r<n;r++) {
        for (int off=0;off<kv;off+=width) {
            int p=(slot+r)*kv+off;
            for (int j=0;j<width;j++) ref[j]=width==512 ? ((p+j)%41-20)/32.0f : ((p+j)%53-26)/32.0f;
            cf_rms_row(ref,ones,ref,width,1e-6f);
            for (int j=0;j<width;j++) if (compare(cpu->v[p+j],ref[j],p+j)) return 1;
            for (int j=0;j<width;j++) ref[j]=((p+j)%41-20)/32.0f;
            cf_rms_row(ref,cpu->kn,ref,width,1e-6f);
            cf_rotate_halves(ref,cpu->angle+r*width,width/2);
            for (int j=0;j<width;j++) if (compare(cpu->k[p+j],ref[j],p+j)) return 1;
        }
        for (int h=0;h<32;h++) {
            int p=(r*32+h)*width;
            for (int j=0;j<width;j++) ref[j]=((p+j)%67-33)*0.0625f;
            cf_rms_row(ref,cpu->qn,ref,width,1e-6f);
            cf_rotate_halves(ref,cpu->angle+r*width,width/2);
            for (int j=0;j<width;j++) if (compare(cpu->q[p+j],ref[j],p+j)) return 1;
        }
    }
    int parts=g4_parts(width,pos+n,n);
    RUN(attend,n*32*parts,256,ADDR(q),ADDR(k),ADDR(v),parts>1 ? ADDR(partial) : ADDR(y),pos,width,n,parts);
    if (parts>1) RUN(merge,n*32*width/128,128,ADDR(partial),0,ADDR(y),parts,n*32,width,width);
    for (int i=0;i<n*32;i++) {
        int offset=(i%32)/(32/(kv/width))*width;
        int end=pos+i/32+1;
        int first=width==256 && end>G4_WINDOW ? end-G4_WINDOW : 0;
        cf_attend_row(cpu->q+i*width,cpu->k+offset,cpu->v+offset,scores,ref,end-first,width,kv,first,cap);
        for (int j=0;j<width;j++) if (compare(cpu->y[i*width+j],ref[j],i*width+j)) return 1;
    }
    return 0;
}

int main(void) {
    void *join,*top,*q4,*q6,*mv4,*mv6,*norm,*act,*rope,*attend,*merge,*host;
    unsigned long address;
    if (open_device(0) || LOAD_KERNEL(q4,ggq4) || LOAD_KERNEL(q6,ggq6) ||
        LOAD_KERNEL(join,g4draft) || LOAD_KERNEL(top,peaks) || LOAD_KERNEL(mv4,g4mv4) || LOAD_KERNEL(mv6,g4mv6) ||
        LOAD_KERNEL(norm,g4norm) || LOAD_KERNEL(act,geglu) ||
        LOAD_KERNEL(rope,g4rope) || LOAD_KERNEL(attend,g4attend) || LOAD_KERNEL(merge,fmerge) ||
        check(alloc_host(&host,sizeof(Data),CU_MEMHOSTALLOC_DEVICEMAP),"test storage")) return 1;
    void *pack=NULL,*mma4=NULL,*mma6=NULL,*long4=NULL,*long6=NULL,*call4=NULL,*call6=NULL;
    int dev,major;
    if (device_get(&dev,0) || attribute(&major,75,dev)) return 1;
    if (major>=8 && (LOAD_KERNEL(pack,g4pack) || LOAD_KERNEL(mma4,g4mma4) || LOAD_KERNEL(mma6,g4mma6) ||
                     LOAD_KERNEL(long4,g4long4) || LOAD_KERNEL(long6,g4long6) ||
                     LOAD_KERNEL(call4,g4call4) || LOAD_KERNEL(call6,g4call6))) return 1;
    cpu=host;
    int bad=check(map_host(&address,host,0),"map test data");
    if (!bad) {
        gpu=(Data *)address;
        bad=activity() || assistant_input(join) || vocabulary(top) || separate_memory(q6) || separate_memory(mv6);
        int widths[]={256,7*256,13*256,G4_D,8192,16384,G4_FF};
        for (int i=0;i<sizeof(widths)/sizeof(widths[0]) && !bad;i++)
            bad=projection(q4,mv4,pack,mma4,long4,call4,GG_Q4_K,widths[i]) ||
                projection(q6,mv6,pack,mma6,long6,call6,GG_Q6_K,widths[i]);
        if (bad) puts("Packed CUDA projection failed");
        else if (dense_rows(norm,act)) { puts("CUDA norm or GeGLU failed"); bad=1; }
        else for (int w=256;w<=512 && !bad;w*=2)
            bad=heads(rope,attend,merge,w,0,3) || heads(rope,attend,merge,w,G4_WINDOW-3,3) ||
                heads(rope,attend,merge,w,G4_WINDOW-1,3) || heads(rope,attend,merge,w,G4_RING+7,3) ||
                heads(rope,attend,merge,w,w==256 ? G4_CONTEXT-3 : 4096-3,3) ||
                heads(rope,attend,merge,w,128,1) || heads(rope,attend,merge,w,G4_RING+1,1) ||
                heads(rope,attend,merge,w,w==256 ? G4_CONTEXT-1 : 4096-1,1);
    }
    if (check(free_host(host),"free test storage") || bad) return 1;
    puts("Gemma 4 CUDA projections, normalization, GeGLU, rotary and causal attention passed");
    return 0;
}
