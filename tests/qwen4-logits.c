// Feed identical tokens at every width, regardless of earlier predictions.
// Each process loads its own launch profile before initializing CUDA.
#include "../src/models/dflash.h"
#include "../src/kernels/cuda.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc,char **argv) {
    if (argc!=4) return 1;
    int save=!strcmp(argv[2],"--save"), exact=!strcmp(argv[2],"--exact");
    if (!save && !exact && strcmp(argv[2],"--report")) return 1;
    if (q_load(argv[1]) || q_cuda() || q_prepare_tiles()) return 1;
    if (cuda_tile_profile()==save || cuda_routing()!=(!save && !exact)) {
        fprintf(stderr,"Unexpected Qwen4 tile profile or router mode\n");
        return 1;
    }
    int vocab=q_vocab();
    QState *s=q_new();
    FILE *f=fopen(argv[3],save ? "wb" : "rb");
    float *scores=malloc(vocab*sizeof(float)), *reference=malloc(vocab*sizeof(float));
    if (!f || !scores || !reference || !s) return 1;
    const int ids[]={791,6864,315,9822,374,12395,13,198,785,220,17,10,17,28,19,13};
    double max_error=0, sum=0;
    int matches=0;
    for (int n=1; n<=Q_TILE; n++) {
        int best=q_tile(s,ids+Q_TILE-n,n,1,scores,NULL);
        if (best<0 || best>=vocab) return 1;
        if (save) {
            if (fwrite(scores,sizeof(float),vocab,f)!=vocab) return 1;
            continue;
        }
        if (fread(reference,sizeof(float),vocab,f)!=vocab) return 1;
        if (exact && memcmp(scores,reference,vocab*sizeof(float))) {
            fprintf(stderr,"Packed projection logits differ at width %d\n",n);
            return 1;
        }
        int want=0;
        for (int i=0; i<vocab; i++) {
            if (reference[i]>reference[want]) want=i;
            double error=fabs((double)scores[i]-reference[i]);
            if (!(error<1e20)) return 1;
            if (error>max_error) max_error=error;
            sum+=error*error;
        }
        matches+=best==want;
    }
    if (!save) {
        if (fgetc(f)!=EOF || ferror(f)) return 1;
        printf("%s, %d logits, %d/%d top tokens match, max error %.8g, RMS error %.8g\n",
               exact ? "Tuned projections" : "Tuned projections with CUDA routing",
               Q_TILE*vocab,matches,Q_TILE,max_error,sqrt(sum/(Q_TILE*vocab)));
    }
    free(reference);
    free(scores);
    q_free(s);
    return fclose(f)!=0 || (exact && matches!=Q_TILE);
}
