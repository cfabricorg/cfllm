// The packed projection profile measures only the dot products. Compare
// its best launch plus hcmix with the single fused kernel on this device.
#include "../src/kernels/cuda.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

int cuda_mixer_trial(int n,int split,const float *low,const void *packed,
                     const float *x,float *out,int repetitions);

static unsigned short matrix[8192*256];
static float x[8*8192], low[8*256], output[2][8*2048+1];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e6*t.tv_sec+t.tv_nsec/1000.;
}

static int choose(int n,const void *packed) {
    int end=n*2048;
    for (int split=0; split<=1; split++) {
        memset(output[split],split ? 0xff : 0,end*sizeof(float));
        output[split][end]=123;
        if (cuda_mixer_trial(n,split,low,packed,x,output[split],3) ||
            output[split][end]!=123) return -1;
    }
    if (memcmp(output[0],output[1],end*sizeof(float))) {
        fprintf(stderr,"Packed mixer mismatch at batch %d\n",n);
        return -1;
    }
    // Alternate launch order. Keep the one-grid implementation on noisy
    // measurements or a near tie, even if the split median is lower.
    int wins=0;
    for (int trial=0; trial<10; trial++) {
        double elapsed[2];
        for (int k=0; k<2; k++) {
            int split=k^(trial&1);
            double start=now();
            if (cuda_mixer_trial(n,split,low,packed,x,output[split],16)) return -1;
            elapsed[split]=now()-start;
        }
        wins+=elapsed[1]<elapsed[0]*0.95;
    }
    fprintf(stderr,"Qwen4 mixer batch %d, split wins %d/10, using %s\n",
            n,wins,wins>=8 ? "two grids" : "one grid");
    return wins>=8;
}

int main(void) {
    if (cuda_start()) return 1;
    for (int i=0; i<8192*256; i++) matrix[i]=((i*37+i/17)%5<2 ? 0xbb00 : 0x3b00)+(i%64);
    for (int i=0; i<8*8192; i++) x[i]=(i%27-13)*0.03125f;
    for (int i=0; i<8*256; i++) low[i]=(i%17-8)*0.125f;
    const void *packed=NULL;
    CudaPack op={matrix,8192,256,&packed};
    void *owner=NULL;
    if (cuda_pack(&op,1,&owner) || !cuda_tile_profile()) return 1;
    unsigned split_mask=0;
    for (int n=1; n<=8; n++) {
        int split=choose(n,packed);
        if (split<0) return 1;
        split_mask|=(unsigned)split<<(n-1);
    }
    cuda_free_tiles(owner);
    printf("#define TILE_SPLIT_MASK %u\n",split_mask);
    return 0;
}
