#include "../src/kernels/cuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e6*t.tv_sec+t.tv_nsec/1000.;
}

static float x[4*8192],out[4*8*2048];
static PackedBatch first,down;
static unsigned short *w;

// Include the stream wait in every call. Discard one warmup group and
// report the median of seven groups. All inputs are synthetic and resident.
static int sample(int rows,int cols,int n) {
    double samples[7];
    for (int j=-1; j<7; j++) {
        double start=now();
        for (int i=0; i<n; i++) {
            if (rows>0 ? cuda_bf16_four(w,x,out,rows,cols) :
                         cuda_experts(4,&first,&down,x,out)) return 1;
        }
        double t=(now()-start)/n;
        if (j>=0) {
            int k=j;
            while (k>0 && t<samples[k-1]) { samples[k]=samples[k-1]; k--; }
            samples[k]=t;
        }
    }
    if (rows) printf("BF16 %dx%d",rows,cols);
    else printf("NVFP4 gate+up+down, 8 experts/row");
    printf(", 4 rows, %.2f us, first output %.9g\n",samples[3],(double)out[0]);
    return 0;
}

int main(int argc,char **argv) {
    if (argc>2) return 1;
    if (cuda_start()) return 1;
    w=malloc(8192*2048*sizeof(*w));
    // Four tokens select 32 experts. Each expert owns three 1M-weight
    // projections, with two weights per byte and one scale per 16 weights.
    unsigned char *data=malloc(96*524288), *scale=malloc(96*65536);
    int failed=1;
    if (!w || !data || !scale) goto done;
    for (int i=0; i<8192*2048; i++) w[i]=0x3e00+i%721;
    for (int i=0; i<4*8192; i++) x[i]=(i%27-13)*0.03125f;
    for (int i=0; i<96; i++) {
        PackedBatch *p=i<64 ? &first : &down;
        int k=i%64;
        p->weights[k]=data+i*524288;
        p->scales[k]=scale+i*65536;
        p->factors[k]=(i+1)*0.00025f;
        for (int j=0; j<524288; j++) data[524288*i+j]=(i*3+j*13+j/23)%256;
        for (int j=0; j<65536; j++) scale[65536*i+j]=(i+j)%65;
    }
    // An output path selects the isolated expert comparison.
    if (argc==2) {
        for (int i=0; i<3; i++) if (sample(0,0,24)) goto done;
        FILE *fp=fopen(argv[1],"wb");
        if (!fp) goto done;
        failed=fwrite(out,1,sizeof(out),fp)!=sizeof(out);
        if (fclose(fp)) failed=1;
        goto done;
    }
    failed=sample(8192,2048,42) || sample(2048,2048,80) || sample(256,8192,80) ||
           sample(8192,256,80) || sample(4,8192,80) || sample(0,0,24);
done:
    free(scale);
    free(data);
    free(w);
    return failed;
}
