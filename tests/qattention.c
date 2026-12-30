#include "../src/kernels/cuda.h"
#include "../src/kernels/qwen4.h"
#include "../src/models/qindex.h"
#include "../src/timing.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float cf_dot(const float *,const float *,int);

enum { LEN=4099 };
static float query[8*8192], keys[LEN*512], values[LEN*512], ref[8*4096], out[8*4096+2];
static int indices[8*ATTENTION_STRIDE];

static void reference(int n,int sparse) {
    for (int r=0; r<n; r++) {
        int *list=indices+r*ATTENTION_STRIDE;
        for (int h=0; h<16; h++) {
            int base=h/8*256;
            float scores[ATTENTION_STRIDE], peak=-1e30f;
            float *q=query+(r*16+h)*512, *y=ref+(r*16+h)*256;
            for (int i=0; i<list[0]; i++) {
                int row=sparse ? list[i+1] : i;
                scores[i]=cf_dot(q,keys+row*512+base,256)/16;
                if (scores[i]>peak) peak=scores[i];
            }
            if (sparse) cf_sparse_values(scores,values+base,q+256,y,list+1,list[0],peak);
            else cf_attention_values(scores,values+base,q+256,y,list[0],peak);
        }
    }
}

static int gpu(int n) {
    return cuda_attention(n,query,keys,values,LEN,indices,out+1,NULL,NULL);
}

static unsigned short w[2048*4096];

static int projected(int n,int bench) {
    static float gated[8*4096], merged[8*4096], separate[8*2048], queued[8*2048];
    CudaOutput a={w,separate,2048,4096}, b={w,queued,2048,4096};
    int trials=bench ? 50 : 1;
    double elapsed[2]={0};
    for (int t=0; t<trials; t++) {
        for (int i=0; i<2; i++) {
            int chain=(t+i)%2;
            double start=seconds();
            if (chain) {
                if (cuda_attention(n,query,keys,values,LEN,indices,merged,&b,NULL)) return 1;
            } else if (cuda_attention(n,query,keys,values,LEN,indices,gated,NULL,NULL) ||
                       cuda_project_group(n,gated,&a,1)) return 1;
            elapsed[chain]+=seconds()-start;
        }
    }
    if (memcmp(merged,gated,n*4096*sizeof(float)) ||
        memcmp(separate,queued,n*2048*sizeof(float))) return 1;
    if (bench) printf("projection rows=%d separate=%.1f us queued=%.1f us\n",
                      n,1e6*elapsed[0]/trials,1e6*elapsed[1]/trials);
    memset(queued,0,n*2048*sizeof(float));
    AttentionLaunch pending;
    if (cuda_attention(n,query,keys,values,LEN,indices,NULL,&b,&pending) ||
        cuda_worker_wait() ||
        memcmp(separate,queued,n*2048*sizeof(float)) ||
        !cuda_attention(n,query,keys,values,LEN,indices,NULL,NULL,NULL)) return 1;
    b.cols=2048;
    return !cuda_attention(n,query,keys,values,LEN,indices,merged,&b,NULL);
}

static int compare(int n,int tokens,int sparse,int bench) {
    for (int r=0; r<n; r++) {
        int *list=indices+r*ATTENTION_STRIDE;
        list[0]=tokens+r<ATTENTION_STRIDE ? tokens+r : ATTENTION_STRIDE-1;
        for (int i=0; i<list[0]; i++) list[i+1]=sparse ? (i*37)%(LEN-8) : i;
    }
    out[0]=out[n*4096+1]=-123;
    reference(n,sparse);
    if (gpu(n) || out[0]!=-123 || out[n*4096+1]!=-123) return 1;
    // A dense tile starts at tokens-1 and advances one key per row.
    // Its implicit grid must agree bit for bit with explicit lists.
    if (!sparse && tokens+n<=ATTENTION_STRIDE) {
        float dense[8*4096+1];
        dense[n*4096]=42;
        if (cuda_attention(n,query,keys,values,tokens+n-1,NULL,dense,NULL,NULL) ||
            dense[n*4096]!=42 || memcmp(dense,out+1,n*4096*sizeof(float))) return 1;
    }
    double max=0;
    for (int i=0; i<n*4096; i++) {
        double err=fabs(out[i+1]-ref[i]);
        if (!(err<0.00005)) {
            fprintf(stderr,"mismatch at %d/%d/%d %.9g vs %.9g\n",n,tokens,i,out[i+1],ref[i]);
            return 1;
        }
        if (err>max) max=err;
    }
    if (!bench) return 0;
    int count=1+3000/(n*(tokens+16));
    double start=seconds();
    for (int i=0; i<count; i++) reference(n,sparse);
    double middle=seconds();
    for (int i=0; i<50; i++) if (gpu(n)) return 1;
    double end=seconds();
    printf("rows=%d tokens=%4d %s CPU=%9.1f us CUDA=%8.1f us error=%.3g\n",
           n,tokens,sparse ? "sparse" : "dense ",1e6*(middle-start)/count,1e6*(end-middle)/50,max);
    return 0;
}

static void fill(float *p,int n) {
    for (int i=0; i<n; i++) p[i]=((int)(rand()%2001)-1000)/512.0f;
}

// Every tile has its own causal limit and split count. Compare the
// single output projection with a sequence of eight-row projections.
static int prompt_attention(void) {
    static float q[EXPERT_BATCH*8192], expected[EXPERT_BATCH*2048], got[EXPERT_BATCH*2048+1];
    static int lists[EXPERT_BATCH*ATTENTION_STRIDE];
    AttentionLaunch launch[EXPERT_TILES];
    CudaOutput projection={w,got,2048,4096};
    fill(q,EXPERT_BATCH*8192);
    int sizes[]={9,10,11,12,13,14,15,16,24,48,72,95,96};
    for (int k=0; k<13; k++) {
        int n=sizes[k];
        for (int sparse=0; sparse<=1; sparse++) {
            int length=sparse ? LEN : 129+n;
            for (int r=0; sparse && r<n; r++) {
                int *list=lists+r*ATTENTION_STRIDE;
                list[0]=r==n-1 ? ATTENTION_STRIDE-1 : 1+r*17;
                for (int i=1; i<=list[0]; i++) list[i]=i*37%(length-n+r+1);
            }
            for (int i=0; i<n; i+=8) {
                CudaOutput part={w,expected+i*2048,2048,4096};
                int *ids=sparse ? lists+i*ATTENTION_STRIDE : NULL;
                int rows=n-i<8 ? n-i : 8;
                if (cuda_attention(rows,q+i*8192,keys,values,length-n+i+rows,ids,NULL,&part,NULL)) return 1;
            }
            memset(got,0xff,sizeof(got));
            got[n*2048]=17;
            if (cuda_attention(n,q,keys,values,length,sparse ? lists : NULL,NULL,&projection,launch) ||
                cuda_worker_wait() || got[n*2048]!=17 || memcmp(expected,got,n*2048*sizeof(float))) return 1;
        }
        if (!cuda_attention(n,q,keys,values,LEN,lists,NULL,&projection,NULL)) return 1;
        // A future key in the last tile must invalidate the entire block.
        lists[(n-2)*ATTENTION_STRIDE+1]=LEN-1;
        if (!cuda_attention(n,q,keys,values,LEN,lists,NULL,&projection,launch)) return 1;
    }
    return 0;
}

static int scoring(int groups,int bench) {
    float *k=malloc(groups*128*sizeof(float));
    float *cpu=malloc(groups*sizeof(float)), *device=malloc((groups+2)*sizeof(float));
    if (!k || !cpu || !device) return 1;
    float q[512];
    int rows[Q_VISIBLE], expected[Q_VISIBLE];
    // Small binary fractions make the four dot products exact across
    // reduction orders. Duplicate keys exercise ties in the top 512.
    for (int i=0; i<512; i++) q[i]=(rand()%17-8)/8.0f;
    for (int i=0; i<groups*128; i++) k[i]=(rand()%17-8)/8.0f;
    memcpy(k+128,k,128*sizeof(float));
    device[0]=device[groups+1]=-999;
    cf_qscore(q,k,cpu,groups);
    if (cuda_qscore(q,k,device+1,groups) || device[0]!=-999 || device[groups+1]!=-999) return 1;
    for (int i=0; i<groups; i++) {
        float score=0;
        for (int h=0; h<4; h++) {
            float dot=0;
            for (int j=0; j<128; j++) dot+=q[h*128+j]*k[i*128+j];
            if (dot>0) score+=dot;
        }
        if (cpu[i]!=score || device[1+i]!=score) return 1;
    }
    int count=q_select(groups*Q_GROUP,cpu,expected);
    if (q_select(groups*Q_GROUP,device+1,rows)!=count ||
        memcmp(expected,rows,count*sizeof(int))) return 1;
    if (bench) {
        int reps=3+65536/groups;
        double start=seconds();
        for (int i=0; i<reps; i++) cf_qscore(q,k,cpu,groups);
        double middle=seconds();
        for (int i=0; i<reps; i++) if (cuda_qscore(q,k,device+1,groups)) return 1;
        double end=seconds();
        printf("Chapel groups=%d CPU=%.1f us CUDA=%.1f us\n",groups,
               1e6*(middle-start)/reps,1e6*(end-middle)/reps);
    }
    float queries[8*512];
    int limits[8];
    float *tile=malloc((8*groups+1)*sizeof(float));
    if (!tile) return 1;
    for (int i=0; i<8*512; i++) queries[i]=(rand()%1531-765)/243.0f;
    for (int r=0; r<8; r++) limits[r]=groups-(7-r)/4;
    // Cover every partial four-warp block and rows ending many blocks
    // before the longest row. Keep the benchmark's adjacent prefixes.
    if (groups==513 && !bench) {
        int tails[]={1,2,3,4,5,511,512,513};
        memcpy(limits,tails,sizeof(tails));
    }
    for (int i=0; i<groups*128; i++) k[i]*=0.17f;
    for (int n=2; n<=8; n++) {
        for (int i=0; i<=n*groups; i++) tile[i]=-999;
        if (cuda_qscore_tile(n,queries,k,tile,groups,limits) || tile[n*groups]!=-999) return 1;
        for (int r=0; r<n; r++) {
            if (cuda_qscore(queries+r*512,k,cpu,limits[r]) ||
                memcmp(tile+r*groups,cpu,limits[r]*sizeof(float))) return 1;
            for (int i=limits[r]; i<groups; i++) if (tile[r*groups+i]!=-999) return 1;
        }
    }
#ifdef __aarch64__
    if (groups<=16384) {
        for (int n=1; n<=8; n++) {
            for (int i=0; i<=n*groups; i++) tile[i]=-999;
            if (cuda_qscore16(n,queries,k,tile,groups,limits) || tile[n*groups]!=-999) return 1;
            for (int r=0; r<n; r++) {
                cf_qscore(queries+r*512,k,cpu,limits[r]);
                if (memcmp(tile+r*groups,cpu,limits[r]*sizeof(float))) {
                    fprintf(stderr,"ARM64 score mismatch row %d groups %d\n",r,limits[r]);
                    return 1;
                }
                for (int i=limits[r]; i<groups; i++) if (tile[r*groups+i]!=-999) return 1;
            }
        }
        if (bench) {
            double start=seconds();
            for (int i=0; i<10; i++)
                if (cuda_qscore16(8,queries,k,tile,groups,limits)) return 1;
            printf("ARM64 order groups=%d CUDA eight rows=%.1f us\n",groups,1e5*(seconds()-start));
        }
    }
#endif
    if (bench) {
        double times[2]={0};
        for (int i=0; i<20; i++) {
            double start=seconds();
            if ((i+1)%4<2) {
                for (int r=0; r<8; r++)
                    if (cuda_qscore(queries+r*512,k,tile+r*groups,limits[r])) return 1;
                times[0]+=seconds()-start;
            } else {
                if (cuda_qscore_tile(8,queries,k,tile,groups,limits)) return 1;
                times[1]+=seconds()-start;
            }
        }
        printf("Eight rows groups=%d serial=%.1f us tiled=%.1f us\n",
               groups,1e5*times[0],1e5*times[1]);
    }
    limits[7]=groups+1;
    tile[0]=-123;
    if (!cuda_qscore_tile(8,queries,k,tile,groups,limits) || tile[0]!=-123) return 1;
    free(tile);
    free(device);
    free(cpu);
    free(k);
    return 0;
}

int main(int argc,char **argv) {
    int bench=argc==2 && !strcmp(argv[1],"--bench");
    if (cuda_start()) return 1;
    fill(query,8*8192);
    fill(keys,LEN*512);
    fill(values,LEN*512);
    for (int i=0; i<2048*4096; i++) w[i]=0x3c00+(i*37)%1021;
    if (prompt_attention()) { puts("CUDA wide prompt attention mismatch"); return 1; }
    int lengths[]={1,8,15,16,17,31,32,33,64,128,256,512,1024,2048};
    for (int n=1; n<=8; n++) {
        for (int i=0; i<14; i++)
            if (compare(n,lengths[i],0,bench && (n==1 || n==4))) return 1;
        if (compare(n,2048,1,bench) || projected(n,bench)) return 1;
    }
    if (!cuda_attention(8,query,keys,values,ATTENTION_STRIDE,NULL,out,NULL,NULL) ||
        !cuda_attention(8,query,keys,values,7,NULL,out,NULL,NULL)) return 1;
    indices[0]=ATTENTION_STRIDE;
    if (!gpu(1)) return 1;
    indices[0]=1;
    indices[1]=LEN-1;
    if (!gpu(2) || !gpu(0) || !gpu(9)) return 1;
    if (scoring(513,bench) || scoring(4096,bench) || scoring(16384,bench) ||
        scoring(32768,bench) || scoring(262144,bench) ||
        !cuda_qscore(query,keys,ref,0) || !cuda_qscore(query,keys,ref,262145)) return 1;
    puts("CUDA attention and Chapel index scores agree on dense and sparse rows, splits and causal limits");
    return 0;
}
