// Device integration, independent of the large checkpoints. Exercise odd
// row counts, tail warps, prompt tiles and a cached decode on the same weights.
// Limit the cache for the slab test without a production tuning flag.
#include "../src/kernels/linear.c"
#include "../src/kernels/ggml.h"
#include "../src/config.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { R=7,C=512,N=9 };
static unsigned char packed[2][R*C/2], scales[R*C/16], mx[R*C/32*17];
static unsigned char q4[R*C/256*144],q6[R*C/256*210];
static unsigned short bf[R*C];
static float x[N*C],ref[R*C],out[N*R+2];

static int compare(Linear project,int type,void *w,const unsigned char *s,float factor) {
    for (int n=N;n>=1;n-=4) {
        out[0]=out[1+R*n]=123;
        if (project(type,w,s,factor,R,C,x,out+1,n)) return 1;
        if (out[0]!=123 || out[1+R*n]!=123) return 1;
        for (int i=0;i<n;i++) for (int r=0;r<R;r++) {
            double sum=0;
            for (int j=0;j<C;j++) sum+=x[i*C+j]*ref[r*C+j];
            float actual=out[1+i*R+r];
            if (!isfinite(actual) || fabs(sum-actual)>0.0002*(1+fabs(sum))) {
                fprintf(stderr,"type %d tile %d row %d input %d: %.9g != %.9g\n",type,n,r,i,(double)actual,sum);
                return 1;
            }
        }
    }
    return 0;
}

static int test(Linear project) {
    const float fp4[]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
    for (int i=0;i<N*C;i++) x[i]=((i*71)%47-23)/32.0f;
    for (int i=0;i<R*C;i++) {
        bf[i]=0x3e00+i%512+(i%3==0 ? 32768 : 0);
        ref[i]=__builtin_cfabric_bf16(bf[i]);
    }
    if (compare(project,LINEAR_BF16,bf,NULL,1)) return 1;
    for (int i=0;i<sizeof(packed[0]);i++) packed[0][i]=53*i+7;
    for (int i=0;i<sizeof(scales);i++) scales[i]=i%127;
    for (int i=0;i<R*C;i++) {
        int s=scales[i/16],e=s/8;
        float scale=ldexp(s%8+(e ? 8 : 0),e ? e-10 : -9);
        ref[i]=fp4[(packed[0][i/2]>>(4*(i%2)))&15]*scale/256;
    }
    if (compare(project,LINEAR_NVFP4,packed[0],scales,1.0f/256)) return 1;
    for (int b=0;b<R*C/32;b++) {
        unsigned char *p=mx+17*b;
        p[0]=123+b%7;
        for (int j=0;j<16;j++) {
            int v=p[1+j]=(b+j*71)&255;
            ref[b*32+j]=ldexp(fp4[v&15],p[0]-127);
            ref[b*32+j+16]=ldexp(fp4[v>>4],p[0]-127);
        }
    }
    if (compare(project,LINEAR_MXFP4,mx,NULL,1)) return 1;
    for (int i=0;i<sizeof(q4);i++) q4[i]=i*79;
    for (int i=0;i<sizeof(q6);i++) q6[i]=i*89;
    for (int b=0;b<R*C/256;b++) {
        q4[b*144+1]=0x1c;
        q4[b*144+3]=0x24;
        q6[b*210+209]=0x10;
    }
    if (gg_unpack(q4,GG_Q4_K,ref,R*C) || compare(project,LINEAR_Q4_K,q4,NULL,1)) return 1;
    if (gg_unpack(q6,GG_Q6_K,ref,R*C) || compare(project,LINEAR_Q6_K,q6,NULL,1)) return 1;
    if (!project(LINEAR_MXFP4,mx,NULL,1,R,48,x,out,N) ||
        !project(LINEAR_NVFP4,packed[1],NULL,1,R,C,x,out,N)) return 1;
    return 0;
}

// Append zero columns to force the general path on the same weights.
// A draft must see the same FP32 logits as the individual decode rows.
static int packed_tiles(Linear project) {
    enum { stride=C+16 };
    static unsigned char w[R*stride/2], sc[R*stride/16];
    static unsigned short padded_bf[R*stride];
    static float input[TILE*C], padded[TILE*stride], expected[R*TILE], got[R*TILE];
    for (int i=0;i<R;i++) {
        memcpy(padded_bf+i*stride,bf+i*C,C*sizeof(unsigned short));
        memcpy(w+i*stride/2,packed[0]+i*C/2,C/2);
        memcpy(sc+i*stride/16,scales+i*C/16,C/16);
    }
    for (int i=0;i<TILE;i++) for (int j=0;j<C;j++)
        padded[i*stride+j]=input[i*C+j]=((i*311+j*77)%73-36)/87.0f;
    if (project(LINEAR_BF16,padded_bf,NULL,1,R,stride,padded,expected,TILE)) return 1;
    for (int n=1;n<=TILE;n++) {
        if (project(LINEAR_BF16,bf,NULL,1,R,C,input,got,n) ||
            memcmp(got,expected,n*R*sizeof(float))) {
            fprintf(stderr,"BF16 decode and reference differ at tile width %d\n",n);
            return 1;
        }
    }
    float factor=0.010344f;
    if (project(LINEAR_NVFP4,w,sc,factor,R,stride,padded,expected,TILE)) return 1;
    for (int n=1;n<=TILE;n++) {
        if (project(LINEAR_NVFP4,packed[0],scales,factor,R,C,input,got,n) ||
            memcmp(got,expected,n*R*sizeof(float))) {
            fprintf(stderr,"NVFP4 decode and reference differ at tile width %d\n",n);
            return 1;
        }
    }
    return 0;
}

// The final three rows have a different scale offset in the staging
// buffer. A multi-token output must retain its full row stride across it.
static int stream_rows(Linear multiply) {
    enum { cols=2048, rows=SLAB/(cols/2+cols/16)+3 };
    unsigned char *w=calloc(rows,cols/2), *sc=calloc(rows,cols/16);
    float *result=malloc((2*rows+2)*sizeof(float));
    if (!w || !sc || !result) return 1;
    float input[2*cols]={0};
    input[0]=1;
    input[2*cols-1]=1;
    for (int i=0;i<rows;i++) {
        w[i*(cols/2)]=2;
        w[(i+1)*(cols/2)-1]=0xa0;
        sc[i*(cols/16)]=56+(i%8);
        sc[(i+1)*(cols/16)-1]=64+((i+1)%8);
    }
    state.room=0;
    result[0]=result[2*rows+1]=123;
    int bad=multiply(LINEAR_NVFP4,w,sc,1,rows,cols,input,result+1,2);
    for (int i=0;!bad && i<rows;i++)
        bad=result[i+1]!=1+(i%8)/8.0f || result[rows+i+1]!=-2-((i+1)%8)/4.0f;
    if (result[0]!=123 || result[2*rows+1]!=123) bad=1;
    free(w);
    free(sc);
    free(result);
    return bad;
}

// Reference the transposed operator directly. Include an existing
// residual, incomplete groups and a vocabulary wider than the input buffer.
static int gradients(void) {
    enum { rows=256, cols=272, big=151936, small=16, n=TILE };
    static unsigned char packed_grad[rows*cols/2], sc[rows*cols/16];
    static unsigned short head[big*small];
    static float dy[big*n], dx[cols*TILE+2], expected[cols*TILE];
    const float fp4[]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
    for (int i=0;i<sizeof(packed_grad);i++) packed_grad[i]=i*79+i/11;
    for (int i=0;i<sizeof(sc);i++) sc[i]=(i*43+i/7)%127;
    for (int i=0;i<big*small;i++) head[i]=0x3e00+i%512+(i%3==0 ? 32768 : 0);
    for (int i=0;i<big*n;i++) dy[i]=(i%13-6)/128.0f;
    LinearWeight four={LINEAR_NVFP4,packed_grad,sc,0.010344f};
    LinearWeight full={LINEAR_BF16,head,NULL,1};
    for (int trial=0;trial<2;trial++) {
        int h=trial ? big : rows, w=trial ? small : cols, batch=trial ? n : TILE;
        for (int t=0;t<batch;t++) {
            for (int j=0;j<w;j++) {
                float sum=(j%11-6)*0.125f;
                for (int i=0;i<h;i++) {
                    int k=i*w+j;
                    float weight;
                    if (trial) weight=__builtin_cfabric_bf16(head[k]);
                    else {
                        int s=sc[k/16],e=s/8;
                        float scale=four.factor*ldexp(s%8+(e ? 8 : 0),e ? e-10 : -9);
                        weight=fp4[(packed_grad[k/2]>>(4*(k%2)))&15]*scale;
                    }
                    sum=(float)((double)sum+(double)dy[t*h+i]*weight);
                }
                expected[t*w+j]=sum;
            }
        }
        for (int count=1;count<=batch;count++) {
            if (trial && count>7 && count!=batch-1 && count!=batch) continue;
            dx[0]=dx[count*w+1]=123;
            for (int i=0;i<count*w;i++) dx[i+1]=(i%w%11-6)*0.125f;
            if (linear_grad(trial ? &full : &four,h,w,dy,dx+1,count)!=1 ||
                dx[0]!=123 || dx[count*w+1]!=123 || memcmp(expected,dx+1,count*w*sizeof(float))) {
                fprintf(stderr,"gradient mismatch at %d x %d and %d positions\n",h,w,count);
                return 1;
            }
        }
    }
    return 0;
}

// Grouped QKV must return the same matrices in the same row order
// as three independent launches, including odd tiles and partial warps.
static int joined_qkv(Linear project) {
    enum { width=256, kv=64, total=width+2*kv };
    static unsigned char weights[total*width/2], sc[total*width/16];
    static float in[TILE*width], expected[TILE*total], got[TILE*total+2];
    LinearWeight w[3];
    for (int i=0;i<sizeof(weights);i++) weights[i]=i*79+i/11;
    for (int i=0;i<sizeof(sc);i++) sc[i]=(i*43+i/7)%127;
    for (int i=0;i<TILE*width;i++) in[i]=(i%47-19)/37.0f;
    for (int i=0;i<3;i++) {
        int base=i ? (width+(i-1)*kv)*width : 0;
        w[i]=(LinearWeight){LINEAR_NVFP4,weights+base/2,sc+base/16,(i+1)/256.0f};
    }
    int sizes[]={1,2,4,7,16,19,32};
    for (int j=0;j<7;j++) {
        int n=sizes[j],offset=0;
        got[0]=got[1+n*total]=123;
        for (int i=0;i<3;i++) {
            int rows=i ? kv : width;
            if (project(w[i].type,w[i].data,w[i].scales,w[i].factor,rows,width,in,expected+offset,n)) return 1;
            offset+=n*rows;
        }
        if (linear_qkv(w,width,kv,n,in,got+1)!=1 || got[0]!=123 || got[1+n*total]!=123 ||
            memcmp(got+1,expected,n*total*sizeof(float))) return 1;
    }
    return 0;
}

// Compare to the unrounded projections over all tile sizes, including
// the second MMA tile, non-power-of-two tails and single-row fallback.
static int tensor_tiles(Linear project) {
    enum { rows=64, cols=384 };
    static unsigned char weights[rows*cols/2], sc[rows*cols/16];
    static unsigned short head[rows*cols];
    static float in[TILE*cols], nv[TILE*rows], bf16[TILE*rows], got[2+TILE*rows];
    for (int i=0;i<sizeof(weights);i++) weights[i]=i*79+(i/cols)*31;
    for (int i=0;i<sizeof(sc);i++) sc[i]=(i*83)%127;
    for (int i=0;i<rows*cols;i++) head[i]=0x3e00+i%512+(i%3==0 ? 32768 : 0);
    for (int i=0;i<TILE*cols;i++) in[i]=((i*311)%217-108)/123.0f;
    if (project(LINEAR_NVFP4,weights,sc,1.0f/256,rows,cols,in,nv,TILE) ||
        project(LINEAR_BF16,head,NULL,1,rows,cols,in,bf16,TILE) ||
        linear_tensor_cores()) return 1;
    // Two 16-row calls must agree bit for bit with a combined launch,
    // including the case where the second tile has only one active row.
    static float split[2][TILE*rows];
    for (int off=0;off<TILE;off+=16) {
        if (project(LINEAR_NVFP4,weights,sc,1.0f/256,rows,cols,in+off*cols,split[0]+off*rows,16) ||
            project(LINEAR_BF16,head,NULL,1,rows,cols,in+off*cols,split[1]+off*rows,16)) return 1;
    }
    for (int n=1;n<=TILE;n++) for (int b=0;b<=1;b++) {
        const float *ref=b ? bf16 : nv;
        got[0]=got[1+n*rows]=123;
        int bad=b ? project(LINEAR_BF16,head,NULL,1,rows,cols,in,got+1,n) :
                    project(LINEAR_NVFP4,weights,sc,1.0f/256,rows,cols,in,got+1,n);
        if (bad || got[0]!=123 || got[1+n*rows]!=123) return 1;
        if (n>16 && memcmp(got+1,split[b],n*rows*sizeof(float))) return 1;
        double err=0,norm=0;
        for (int i=0;i<n*rows;i++) {
            double diff=got[1+i]-ref[i];
            err+=diff*diff;
            norm+=ref[i]*ref[i];
        }
        double tolerance=n<4 ? 0 : 0.00001;
        if (!(err<=tolerance*tolerance*norm)) {
            fprintf(stderr,"%s tile %d relative error %.9g\n",b ? "BF16" : "NVFP4",n,sqrt(err/norm));
            return 1;
        }
    }
    return 0;
}

// A resident BF16 batch wider than the usual output buffer must
// preserve every logit in row order, including a partial input tile.
static int wide_head(Linear project) {
    enum { rows=WIDTH+2048, cols=128 };
    static unsigned short weights[rows*cols];
    static float input[TILE*cols], logits[TILE*rows+2];
    for (int i=0;i<TILE;i++) input[i*cols+i]=1;
    for (int j=0;j<rows;j++) weights[j*cols+j%TILE]=0x4000;
    for (int n=TILE-1;n<=TILE;n++) {
        logits[0]=logits[1+n*rows]=123;
        if (project(LINEAR_BF16,weights,NULL,1,rows,cols,input,logits+1,n) ||
            logits[0]!=123 || logits[1+n*rows]!=123) return 1;
        for (int i=0;i<n;i++) for (int j=0;j<rows;j++)
            if (logits[1+i*rows+j]!=(j%TILE==i ? 2 : 0)) return 1;
    }
    return 0;
}

// Gemma 3 spans more than one device peaks launch. An equal score
// in the tail must lose to the earlier token.
static int gemma3_head(void) {
    enum { rows=262208,cols=32 };
    static unsigned short weights[rows*cols];
    static float input[cols];
    weights[(rows-1)*cols]=weights[5*cols+1]=0x4000;
    input[0]=1;
    for (int tie=0;tie<2;tie++) {
        int id=-1,expected=tie ? 5 : rows-1;
        input[1]=tie;
        if (linear_greedy(LINEAR_BF16,weights,rows,cols,input,&id) || id!=expected) {
            fprintf(stderr,"Gemma 3 head expected token %d, got %d\n",expected,id);
            return 1;
        }
    }
    return 0;
}

// Straddle a full 32-row output buffer. Alternate between a unique
// final winner and an exact tie with an earlier slice of the first slab.
static int greedy_rows(void) {
    enum { rows=WIDTH+7, cols=128 };
    static unsigned short weights[rows*cols];
    static float input[TILE*cols];
    int ids[TILE+2];
    for (int i=0;i<TILE;i++) {
        input[i*cols+i]=1;
        weights[(rows-1)*cols+i]=0x4000;
        if (i%2) weights[(i*1024+1)*cols+i]=0x4000;
    }
    int widths[]={2,7,17,31,32};
    for (int j=0;j<5;j++) {
        int n=widths[j];
        ids[0]=ids[n+1]=-1;
        if (linear_greedy_rows(LINEAR_BF16,weights,rows,cols,input,ids+1,n)) return 1;
        if (ids[0]!=-1 || ids[n+1]!=-1) return 1;
        for (int i=0;i<n;i++) if (ids[i+1]!=(i%2 ? i*1024+1 : rows-1)) return 1;
    }
    input[cols]=NAN;
    int rejected=linear_greedy_rows(LINEAR_BF16,weights,rows,cols,input,ids,TILE);
    input[cols]=0;
    return rejected!=1;
}

// Qwen3 and GPT-OSS share this mirror. Check a causal tile against a
// double-precision reference and then replay its rows one at a time.
static int attention_tile(int device,int stride,int split) {
    enum { width=4096, tile=32 };
    int length=split ? 256*LINEAR_KV_PARTS+tile-1 : 2051;
    int d=stride/8,heads=width/d;
    float *k=malloc(length*stride*sizeof(float)),*v=malloc(length*stride*sizeof(float));
    float *q=malloc(tile*width*sizeof(float)),*a=malloc((tile*width+2)*sizeof(float));
    float sinks[64],row[width];
    if (!k || !v || !q || !a || !linear_open(device,0)) return 1;
    LinearAttention run=linear_attention(1,stride,length);
    if (!run || linear_attention_capacity()!=length) return 1;
    if (split && (linear_tensor_cores() || linear_split_attention())) return 1;
    for (int i=0;i<length*stride;i++) {
        k[i]=(i*97U%523-261.0f)*.006f;
        v[i]=(i*707U%383-191.0f)*.01f;
    }
    for (int i=0;i<tile*width;i++) q[i]=(i*8677U%419-209.0f)*.009f;
    for (int h=0;h<64;h++) sinks[h]=h*.18f-6;
    const float *sink=d==64 ? sinks : NULL;
    if (run(0,0,1,q,k,v,a,sink,0) || run(0,length,1,q,k,v,a,sink,0)) return 1;
    int cases[][3]={{63,1,0},{113,32,0},{241,32,0},{510,5,0},{1013,32,0},
                    {length-tile,tile,0},{124,9,128},{133,1,1}};
    for (int t=0;t<sizeof(cases)/sizeof(cases[0]);t++) {
        int pos=cases[t][0],n=cases[t][1],window=cases[t][2];
        a[0]=a[1+n*width]=123;
        // A replaced suffix after a rewind must overwrite the old device rows.
        for (int i=pos*stride;i<(pos+n)*stride;i++) v[i]+=1;
        if (run(0,pos,n,q,k,v,a+1,sink,window)!=1 || a[0]!=123 || a[1+n*width]!=123) return 1;
        for (int r=0;r<n;r++) {
            int end=pos+r+1,first=window && end>window ? end-window : 0;
            const float *actual=a+1+r*width;
            if (run(0,end-1,1,q+r*width,k,v,row,sink,window)!=1 ||
                memcmp(row,actual,sizeof(row))) return 1;
            // At maximum scratch occupancy compare every channel to
            // replay, and check one rotating head per row in double.
            for (int h=0;h<heads;h++) {
                if (end>2048 && h!=r) continue;
                int offset=(h/(heads/8))*d;
                double sum[128]={0},mass=sink ? exp(sink[h]) : 0;
                for (int i=first;i<end;i++) {
                    int base=i*stride+offset;
                    double dot=0;
                    for (int j=0;j<d;j++) dot+=(double)q[r*width+h*d+j]*k[base+j];
                    double w=exp(dot/sqrt(d));
                    mass+=w;
                    for (int j=0;j<d;j++) sum[j]+=w*v[base+j];
                }
                for (int j=0;j<d;j++) {
                    float y=actual[h*d+j];
                    if (!isfinite(y) || fabs(y-sum[j]/mass)>3e-5) {
                        fprintf(stderr,"KV stride %d pos %d head %d column %d: %g vs %g\n",
                                stride,end-1,h,j,y,sum[j]/mass);
                        return 1;
                    }
                }
            }
        }
    }
    free(a); free(q); free(v); free(k);
    linear_close();
    return 0;
}

int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"--cuda") && strcmp(argv[1],"--hip"))) return 1;
    int device=!strcmp(argv[1],"--hip") ? DEVICE_HIP : DEVICE_CUDA;
    if (attention_tile(device,1024,0) || attention_tile(device,512,0) ||
        (device==DEVICE_CUDA && attention_tile(device,1024,1))) return 1;
    Linear project=linear_open(device,0);
    if (!project || test(project) || packed_tiles(project) || joined_qkv(project) || gemma3_head()) return 1;
    if (!strcmp(argv[1],"--cuda")) {
        if (gradients() || wide_head(project) || greedy_rows() || tensor_tiles(project) ||
            wide_head(project) || greedy_rows() || joined_qkv(project)) return 1;
        state.page=0;
        state.room=0;
        LinearWeight staged[3];
        for (int i=0;i<3;i++) staged[i]=(LinearWeight){LINEAR_NVFP4,packed[1],scales,1};
        if (linear_qkv(staged,16,16,1,x,out) ||
            linear_grad(staged,16,16,x,out,1)) return 1;
        int ids[N];
        if (linear_greedy_rows(LINEAR_BF16,bf,R-1,C,x,ids,N)!=-1) return 1;
    }
    // Force staging on integrated devices as well as discrete GPUs.
    state.page=0;
    if (stream_rows(project)) return 1;
    linear_close();
    printf("KV attention, BF16, NVFP4, MXFP4, Q4_K and Q6_K passed (%s)\n",argv[1]);
    return 0;
}
