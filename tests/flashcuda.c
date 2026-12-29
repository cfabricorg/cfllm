// Device parity without a checkpoint. Observe mapped results only after
// the request stream drains, using the same CFabric PTX as cfllm.
#include "../src/kernels/cuda.c"

typedef struct {
    FAddr args[12];
    unsigned char weights[2*3*1536*8*144];
    float x[4*10240],y[10240],bias[128],prob[16];
    int ids[16];
    unsigned short cache[576*8192];
    float partial[20*32*514],reference[20*32*514];
    float packed[10240],state[48*128*128],next[48*128*128],output[6144],a[48],dt[48];
} Data;
static Data *cpu,*gpu;
#define ADDR(member) ((FAddr)(gpu->member))
#define GRID(fn,blocks,threads,...) do { \
    FAddr args[12]={__VA_ARGS__}; \
    memcpy(cpu->args,args,sizeof(args)); \
    if (enqueue(fn,gpu->args,blocks,threads,WORKER_STREAM) || \
        check(sync_stream(WORKER_STREAM),"Flash parity")) return 1; \
} while (0)

static int close_value(float got,float want) {
    if (fabs(got-want)<=5e-5*(1+fabs(want))) return 0;
    fprintf(stderr,"Flash CUDA mismatch %.9g vs %.9g\n",got,want);
    return 1;
}

// Fixed-point products use one scale per matrix and independent A8 scales
// per token. Include zero input, both signs, half ties and a partial grid.
static int ternary_projection(void) {
    void *quant,*dot;
    if (LOAD_KERNEL(quant,fquant) || LOAD_KERNEL(dot,fternary)) return 1;
    int rows[]={7,3,3},cols=512;
    float scale[]={0.125f,0.25f,0.5f};
    // Distinct matrix strides and scales exercise both Q/K and K/V
    // boundaries in the middle of a thread block.
    for (int m=0;m<3;m++) {
        unsigned char *w=cpu->weights+m*1024;
        for (int i=0;i<rows[m]*cols/4;i++) {
            int bits=0,u=(i*17+m*5)%81;
            for (int j=0;j<4;j++,u/=3) bits=4*bits+u%3;
            w[i]=bits;
        }
        memcpy(w+rows[m]*cols/4,scale+m,sizeof(float));
    }
    for (int t=0;t<4;t++) for (int j=0;j<cols;j++)
        cpu->x[t*cols+j]=(t==3 ? 0 : (j ? (j*7%229-114)*0.5f : -127.f)*(1<<t));
    for (int count=1;count<=4;count+=3) {
        GRID(quant,count,256,ADDR(x),ADDR(packed),ADDR(prob),cols);
        GRID(dot,4,128,ADDR(weights),ADDR(packed),ADDR(prob),ADDR(y),rows[0],cols,count==4,
             ADDR(weights+1024),ADDR(y+28),rows[1],ADDR(weights+2048),ADDR(y+56));
        for (int m=0;m<3;m++) for (int t=0;t<count;t++) for (int i=0;i<rows[m];i++) {
            int sum=0;
            for (int j=0;j<cols;j++) {
                int bits=cpu->weights[m*1024+i*cols/4+j/128*32+j%32];
                int w=((bits>>(6-2*(j/32%4)))&3)-1;
                float a=cpu->x[t*cols+j]/(1<<t);
                int q=(int)a;
                if ((q&1) && a!=q) q+=a>0 ? 1 : -1;
                if (((signed char *)cpu->packed)[t*cols+j]!=q) return 1;
                sum+=w*q;
            }
            if (close_value(cpu->y[m*28+t*rows[m]+i],sum*(1<<t)*scale[m])) return 1;
        }
    }
    return 0;
}

static int projections(void *fn,int type,int cols) {
    int stride=gg_row_bytes(type,cols);
    for (int i=0;i<21*stride;i++) cpu->weights[i]=i*79+i/11;
    int block=gg_row_bytes(type,1);
    if (!block) block=gg_row_bytes(type,32);
    if (!block) block=gg_row_bytes(type,128);
    if (!block) block=gg_row_bytes(type,256);
    for (int i=0;i<21*stride;i+=block) {
        unsigned char *p=cpu->weights+i;
        if (type==GG_F32) *(float *)p=(i%37-18)/64.0f;
        else if (type==GG_Q6_K) p[209]=0x84;
        else if (type==GG_Q4_K || type==GG_Q5_K) { p[1]=0x08; p[3]=0x10; }
        else p[1]=type==GG_BF16 ? 0x3e : 0x18;
        if (type==GG_Q4_1 || type==GG_Q5_1) p[3]=0x10;
    }
    for (int i=0;i<4*cols;i++) cpu->x[i]=(i%37-18)/64.0f;
    cpu->ids[0]=1; cpu->ids[1]=0; cpu->ids[2]=2; cpu->ids[3]=1;
    if (type==GG_Q4_K || type==GG_Q5_K || type==GG_Q6_K || type==GG_Q8_0) {
        if (type==GG_Q4_K && LOAD_KERNEL(fn,fsq4)) return 1;
        if (type==GG_Q5_K && LOAD_KERNEL(fn,fsq5)) return 1;
        if (type==GG_Q6_K && LOAD_KERNEL(fn,fsq6)) return 1;
        if (type==GG_Q8_0 && LOAD_KERNEL(fn,fq8)) return 1;
        GRID(fn,7,128,ADDR(weights),ADDR(x),ADDR(y),7,cols,4,ADDR(ids),cols);
    } else {
        GRID(fn,2,128,ADDR(weights),ADDR(x),ADDR(y),type,7,cols,stride,0,0,0);
        for (int i=0;i<4;i++) {
            GRID(fn,2,128,ADDR(weights),ADDR(x+i*cols),ADDR(y+28),type,7,cols,stride,0,1,0);
            if (memcmp(cpu->y+i*7,cpu->y+28,7*sizeof(float))) return 1;
            if (type==GG_F16) {
                for (int j=0;j<7;j++) {
                    float row[512];
                    if (gg_unpack(cpu->weights+j*stride,type,row,cols)) return 1;
                    double ref=0;
                    for (int k=0;k<cols;k++) ref+=row[k]*cpu->x[i*cols+k];
                    if (close_value(cpu->y[i*7+j],ref)) return 1;
                }
            }
        }
        GRID(fn,7,128,ADDR(weights),ADDR(x),ADDR(y),type,7,cols,stride,cols,4,ADDR(ids));
    }
    if (type==GG_Q1_0) {
        void *binary;
        if (LOAD_KERNEL(binary,fbinary)) return 1;
        GRID(binary,2,128,ADDR(weights),ADDR(x),ADDR(y+28),7,cols,1);
        for (int i=0;i<4;i++) {
            GRID(binary,1,128,ADDR(weights),ADDR(x+i*cols),ADDR(y+56),7,cols,0);
            if (memcmp(cpu->y+28+i*7,cpu->y+56,7*sizeof(float))) return 1;
            GRID(fn,2,128,ADDR(weights),ADDR(x+i*cols),ADDR(y+56),type,7,cols,stride,0,1,0);
            for (int j=0;j<7;j++)
                if (close_value(cpu->y[28+i*7+j],cpu->y[56+j])) return 1;
        }
    }
    for (int j=0;j<28;j++) {
        float row[512];
        const unsigned char *p=cpu->weights+(cpu->ids[j/7]*7+j%7)*stride;
        if (type==GG_F32) memcpy(row,p,cols*4);
        else if (gg_unpack(p,type,row,cols)) return 1;
        double ref=0;
        for (int i=0;i<cols;i++) ref+=row[i]*cpu->x[j/7*cols+i];
        if (close_value(cpu->y[j],ref)) { fprintf(stderr,"type %d row %d\n",type,j); return 1; }
    }
    return 0;
}

// Compare all four outputs against the original single-position kernels,
// including the gap between adjacent GLM K inputs and the 64-column tail.
static int four_rows(void) {
    void *single,*batch;
    for (int i=0;i<4*10240;i++) cpu->x[i]=(i%37-18)/55.8f;
    int ds[]={512,768,1536,2048,5120,10240};
    for (int q=0;q<6;q++) for (int k=0;k<(q ? 3 : 4);k++) {
        int type=k==0 ? GG_Q4_K : k==1 ? GG_Q5_K : k==2 ? GG_Q6_K : GG_Q8_0;
        int d=k==3 ? 192 : ds[q], heads=k==3 ? 2 : 1,step=k==3 ? 256 : d;
        int stride=gg_row_bytes(type,d),block=gg_row_bytes(type,k==3 ? 32 : 256);
        for (int i=0;i<8*stride;i++) cpu->weights[i]=i*79+i/11;
        for (int i=0;i<8*stride;i+=block) {
            if (k==2) cpu->weights[i+209]=0x84;
            else { cpu->weights[i+1]=0x18; cpu->weights[i+3]=0x10; }
        }
        if (k==3) {
            if (LOAD_KERNEL(single,fq8) || LOAD_KERNEL(batch,fbq8)) return 1;
            GRID(batch,2,128,ADDR(weights),ADDR(x),ADDR(y),4,d,heads,step);
        } else {
            if (k==0 && (LOAD_KERNEL(single,fsq4) || LOAD_KERNEL(batch,fq4x4))) return 1;
            if (k==1 && (LOAD_KERNEL(single,fsq5) || LOAD_KERNEL(batch,fq5x4))) return 1;
            if (k==2 && (LOAD_KERNEL(single,fsq6) || LOAD_KERNEL(batch,fq6x4))) return 1;
            GRID(batch,2,128,ADDR(weights),ADDR(x),ADDR(y),8,d,4);
        }
        for (int t=0;t<4;t++) {
            GRID(single,2,128,ADDR(weights),ADDR(x+step*heads*t),ADDR(y+32+8*t),8/heads,d,heads,0,step);
        }
        if (memcmp(cpu->y,cpu->y+32,32*sizeof(float))) {
            fprintf(stderr,"Four-row projection mismatch for type %d cols %d\n",type,d);
            return 1;
        }
    }
    return 0;
}

static int adjacent_rows(void) {
    void *single,*pair;
    if (LOAD_KERNEL(single,fsq4) || LOAD_KERNEL(pair,fdual)) return 1;
    for (int i=0;i<3*2048*144;i++) cpu->weights[i]=i*79+i/11;
    for (int i=0;i<3*2048*144;i+=144) {
        cpu->weights[i+1]=0x18;
        cpu->weights[i+3]=0x10;
    }
    for (int i=0;i<2560;i++) cpu->x[i]=(i%37-18)/55.8f;
    cpu->ids[0]=1; cpu->ids[1]=0; cpu->ids[2]=2; cpu->ids[3]=1;
    // Include two unrolled iterations, a partial group and a repeated expert.
    const int cases[][4]={{4096,256,1,0},{512,768,1,0},{512,1536,1,0},
                          {512,2048,1,0},{512,2560,1,0},{1536,256,4,0},{2048,256,4,256}};
    for (unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);i++) {
        int rows=cases[i][0],cols=cases[i][1],n=cases[i][2],step=cases[i][3];
        FAddr ids=n>1 ? ADDR(ids) : 0;
        GRID(single,rows*n/4,128,ADDR(weights),ADDR(x),ADDR(y),rows,cols,n,ids,step);
        GRID(pair,rows*n/8,128,ADDR(weights),ADDR(x),ADDR(packed),rows,cols,n,ids,step);
        if (memcmp(cpu->y,cpu->packed,rows*n*sizeof(float))) return 1;
    }
    return 0;
}

static int expert_products(void) {
    void *single,*fused,*vec;
    if (LOAD_KERNEL(single,fsq4) || LOAD_KERNEL(fused,fglu) || LOAD_KERNEL(vec,fvec)) return 1;
    const int bytes=3*1536*8*144;
    for (int i=0;i<2*bytes;i++) cpu->weights[i]=i*79u+i/11;
    for (int i=0;i<2*bytes;i+=144) {
        cpu->weights[i+1]=0x14;
        cpu->weights[i+3]=0x10;
    }
    for (int i=0;i<4*2048;i++) cpu->x[i]=(i%37-18)/55.8f;
    for (int i=0;i<16;i++) cpu->ids[i]=(i+i/4)%3;
    for (int n=1;n<=4;n*=4) {
        int count=n*4*1536;
        for (int i=0;i<n;i++) {
            GRID(single,1536,128,ADDR(weights),ADDR(x+2048*i),ADDR(reference+6144*i),
                 1536,2048,4,ADDR(ids+4*i),0);
            GRID(single,1536,128,ADDR(weights+bytes),ADDR(x+2048*i),ADDR(reference+count+6144*i),
                 1536,2048,4,ADDR(ids+4*i),0);
        }
        GRID(vec,count/256,256,ADDR(reference),ADDR(reference+count),count,1,0,0,0);
        GRID(fused,count/4,128,ADDR(weights),ADDR(weights+bytes),ADDR(x),ADDR(partial),ADDR(ids));
        if (memcmp(cpu->reference,cpu->partial,count*sizeof(float))) return 1;
    }
    return 0;
}

static int router_rows(void *fn) {
    float *weights=(float *)cpu->weights;
    for (int i=0;i<2048;i++) cpu->x[i]=(i%13-6)/16.0f;
    for (int i=0;i<8*2048;i++) weights[i]=(i%31-15)/32.0f;
    GRID(fn,2,128,ADDR(weights),ADDR(x),ADDR(y),GG_F32,8,2048,8192,0,1,0);
    for (int i=0;i<8;i++) {
        float sum=0;
        for (int j=0;j<2048;j++) sum+=weights[i*2048+j]*cpu->x[j];
        if (cpu->y[i]!=sum) return 1;
    }
    return 0;
}

static int latent(void *fn) {
    for (int i=0;i<2048;i++) cpu->x[i]=0;
    for (int i=0;i<3*576;i++) cpu->cache[i]=i<576 ? 0x3c00 : i<1152 ? 0x4000 : 0x7e00;
    cpu->x[0]=8; cpu->x[192+1024]=8;
    GRID(fn,1,128,ADDR(x),ADDR(x+1024),ADDR(cache),ADDR(y),2,2,1,512,512,fg_float(0.0625f),1);
    for (int i=0;i<1024;i++)
        if (close_value(cpu->y[i],i<512 ? 1+1/(1+exp(-1)) : 1.5)) return 1;
    // 126 empty partitions must not leak the NaN sentinel or change mass.
    void *merge;
    if (LOAD_KERNEL(merge,fmerge)) return 1;
    GRID(fn,64,128,ADDR(x),ADDR(x+1024),ADDR(cache),ADDR(partial),2,2,1,512,512,fg_float(0.0625f),128);
    GRID(merge,8,128,ADDR(partial),ADDR(x),ADDR(y),128,2,512,512);
    for (int i=0;i<1024;i++)
        if (close_value(cpu->y[i],i<512 ? 1+1/(1+exp(-1)) : 1.5)) return 1;
    // The specialized GLM kernel traverses time and head axes in a
    // different order. Check every head both before and after splitting.
    void *mla;
    if (LOAD_KERNEL(mla,fmla)) return 1;
    memset(cpu->x,0,sizeof(cpu->x));
    for (int h=0;h<20;h++) {
        cpu->x[h*512]=h;
        cpu->x[10240+h*256+192]=1;
    }
    for (int n=1;n<=16;n*=16) {
        GRID(mla,5*n,128,ADDR(x),ADDR(x+10240),ADDR(cache),n==1 ? ADDR(y) : ADDR(partial),
             2,20,1,512,512,fg_float(0.0625f),n);
        if (n>1) GRID(merge,80,128,ADDR(partial),ADDR(x),ADDR(y),16,20,512,512);
        for (int j=0;j<10240;j++)
            if (close_value(cpu->y[j],1+1/(1+exp(-(j/512+1)/16.0)))) return 1;
    }
    // A one-position sum reproduces the latent at every head. Give
    // every lane a different value so a transposed cache cannot pass.
    void *store;
    if (LOAD_KERNEL(store,fstore)) return 1;
    for (int i=0;i<2*576;i++) cpu->packed[i]=i-600;
    GRID(store,3,256,ADDR(cache),ADDR(packed),0,1152,1152);
    GRID(mla,5,128,ADDR(x),ADDR(x+10240),ADDR(cache+576),ADDR(y),1,20,1,512,512,fg_float(0.0625f),1);
    for (int i=0;i<10240;i++) if (cpu->y[i]!=cpu->packed[576+i%512]) return 1;
    return 0;
}

// Both implementations must agree at the same span count, including
// the last rotary pair, uneven span lengths and every output channel.
static int paired_attention(void) {
    void *single,*pair,*merge;
    if (LOAD_KERNEL(single,fmla) || LOAD_KERNEL(pair,fmlapair) || LOAD_KERNEL(merge,fmerge)) return 1;
    FlashShape shape={0};
    shape.family=FLASH_GLM;
    if (fg_schedule(&shape,8)!=0 || fg_schedule(&shape,9)!=1 ||
        fg_schedule(&shape,512)!=1 || fg_schedule(&shape,513)!=2) return 1;
    for (int i=0;i<8192*576;i++)
        cpu->cache[i]=0x3000+(i*17+i/37)%2048+(i%3 ? 0 : 0x8000);
    for (int i=0;i<20*(512+256);i++) cpu->x[i]=(i%47-23)/64.0f;
    const int lengths[]={513,2047,8192};
    for (int i=0;i<3;i++) {
        int n=lengths[i];
        GRID(single,160,128,ADDR(x),ADDR(x+10240),ADDR(cache),ADDR(reference),
             n,20,1,512,512,fg_float(0.0625f),32);
        GRID(pair,80,128,ADDR(x),ADDR(x+10240),ADDR(cache),ADDR(partial),
             n,fg_float(0.0625f),32);
        if (memcmp(cpu->reference,cpu->partial,sizeof(cpu->partial))) {
            fprintf(stderr,"Paired GLM partials differ at context %d\n",n);
            return 1;
        }
        GRID(merge,80,128,ADDR(partial),0,ADDR(y),32,20,512,512);
        // Compare with the former 16-span schedule after normalization.
        GRID(single,80,128,ADDR(x),ADDR(x+10240),ADDR(cache),ADDR(reference),
             n,20,1,512,512,fg_float(0.0625f),16);
        GRID(merge,80,128,ADDR(reference),0,ADDR(packed),16,20,512,512);
        for (int j=0;j<20*512;j++) if (close_value(cpu->y[j],cpu->packed[j])) return 1;
    }
    return 0;
}

static int routing(void *fn) {
    for (int i=0;i<64;i++) { cpu->x[i]=0; cpu->bias[i]=0; }
    cpu->x[55]=-2;
    cpu->bias[55]=1;
    GRID(fn,1,32,ADDR(x),ADDR(bias),ADDR(ids),ADDR(prob),64,4);
    if (cpu->ids[0]!=55 || cpu->ids[1]!=0 || cpu->ids[2]!=1 || cpu->ids[3]!=2) return 1;
    float p=1/(1+exp(2));
    if (close_value(cpu->prob[0],1.8*p/(1.5+p)) || close_value(cpu->prob[2],0.9/(1.5+p))) return 1;
    // A tile has four independent top-k lists, one per thread block.
    for (int i=0;i<256;i++) cpu->x[i]=0;
    for (int i=0;i<4;i++) cpu->x[64*i+10+i]=4;
    cpu->bias[55]=0;
    GRID(fn,4,32,ADDR(x),ADDR(bias),ADDR(ids),ADDR(prob),64,4);
    for (int i=0;i<4;i++) {
        if (cpu->ids[4*i]!=10+i || cpu->ids[4*i+1]!=0 || cpu->ids[4*i+3]!=2) return 1;
        if (cpu->prob[4*i]!=cpu->prob[0]) return 1;
    }
    return 0;
}

static int recurrence(void) {
    void *conv,*update;
    if (LOAD_KERNEL(conv,fconv) || LOAD_KERNEL(update,fdelta)) return 1;
    for (int i=0;i<16;i++) cpu->x[i]=i%4==3 ? 2 : 1;
    for (int j=0;j<4;j++) cpu->packed[j]=1;
    GRID(conv,1,32,ADDR(packed),ADDR(x),ADDR(state),0,4,ADDR(state));
    if (close_value(cpu->packed[0],2/(1+exp(-2)))) return 1;
    for (int j=0;j<4;j++) cpu->packed[j]=0;
    GRID(conv,1,32,ADDR(packed),ADDR(x),ADDR(state),1,4,ADDR(next));
    if (close_value(cpu->packed[3],1/(1+exp(-1))) || cpu->state[2]!=1 ||
        cpu->next[1]!=1 || cpu->next[2]!=0) return 1;
    for (int n=32;n<=48;n+=16) {
        memset(cpu->packed,0,sizeof(cpu->packed));
        for (int i=0;i<16;i++) {
            cpu->packed[i*128+i]=1;
            cpu->packed[2048+i*128+i]=1;
        }
        for (int i=0;i<n;i++) {
            cpu->dt[i]=0; cpu->a[i]=-1; cpu->x[i]=0; cpu->x[n+i]=0;
            cpu->packed[4096+i*128]=i+1;
        }
        for (int step=0;step<3;step++) {
            FAddr dst=step==1 ? ADDR(next) : ADDR(state);
            GRID(update,n*32,128,ADDR(packed),ADDR(x),ADDR(dt),ADDR(a),ADDR(state),ADDR(output),
                 n,step==1,dst,ADDR(x)+n*sizeof(float));
            for (int i=0;i<n;i++) {
                float want=(i+1)*(step==1 ? 0.625 : 0.5);
                int j=i*128*128+i%16;
                if (close_value(cpu->state[j],(i+1)*0.5f) ||
                    (step==1 && close_value(cpu->next[j],want)) ||
                    close_value(cpu->output[i*128],want/sqrt(128))) return 1;
            }
        }
    }
    return 0;
}

static int vision(void) {
    int major,device;
    if (device_get(&device,0) || attribute(&major,75,device)) return 1;
    if (major<8) return 0;
    void *matrix;
    if (LOAD_KERNEL(matrix,vlinear)) return 1;
    // Permuted identity over two K tiles with an independent channel bias.
    unsigned short *w=(unsigned short *)cpu->weights;
    for (int j=0;j<32;j++) {
        cpu->bias[j]=j*0.25f;
        for (int i=0;i<32;i++) w[32*j+i]=i==(j*7)%32 ? 0x3c00 : 0;
    }
    for (int i=0;i<16*32;i++) cpu->x[i]=i-240;
    GRID(matrix,1,128,ADDR(weights),ADDR(x),ADDR(y),ADDR(bias),32,32);
    for (int i=0;i<16;i++) for (int j=0;j<32;j++)
        if (close_value(cpu->y[32*i+j],cpu->x[32*i+(j*7)%32]+cpu->bias[j])) return 1;
    return 0;
}

int main(void) {
    void *host,*proj,*att,*router;
    FAddr ptr;
    if (open_device(0) || LOAD_KERNEL(proj,fproject) || LOAD_KERNEL(att,fattend) ||
        LOAD_KERNEL(router,froute) || check(alloc_host(&host,sizeof(Data),2),"controls") ||
        check(map_host(&ptr,host,0),"map")) return 1;
    cpu=host;
    gpu=(Data *)ptr;
    int types[]={GG_F32,GG_F16,GG_BF16,GG_Q5_0,GG_Q8_0,GG_Q4_K,GG_Q5_K,GG_Q6_K,
                 GG_Q4_0,GG_Q4_1,GG_Q5_1,GG_IQ4_NL,GG_IQ4_XS,GG_Q1_0};
    for (int i=0;i<sizeof(types)/sizeof(*types);i++)
        if (projections(proj,types[i],types[i]==GG_Q8_0 ? 192 : 512)) return 1;
    if (ternary_projection() || adjacent_rows() || expert_products() || four_rows() || router_rows(proj) || latent(att) || paired_attention() || routing(router) || recurrence() || vision() || free_host(host)) return 1;
    puts("Flash CUDA packed slices, compact attention biased routing and recurrent state passed");
    return 0;
}
