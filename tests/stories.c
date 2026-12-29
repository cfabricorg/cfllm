#include "../src/models/stories.h"
#include "../src/kernels/cuda.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

static Story s, gpu;

// Keep real prompt KV and the target RNG intact. Change only the
// proposer's view of an earlier suffix to force a hit or a correction.
static int check_pair(int n) {
    char prompt[512],piece[8];
    memset(prompt,'I',n-1);
    prompt[n-1]=0;
    gpu.limit=n==510 ? 3 : 6;
    gpu.sampling.temperature=0.9;
    gpu.sampling.top_p=0.95;
    gpu.sampling.top_k=40;
    gpu.sampling.seed=42;
    int ids[6];
    if (stories_begin(&gpu,prompt)!=n) return 1;
    gpu.lookup.width=0;
    for (int i=0;i<gpu.limit;i++) {
        ids[i]=stories_next(&gpu,piece);
        if (ids[i]<3) return 1;
    }
    unsigned rng=gpu.rng;
    for (int hit=0;hit<=1;hit++) {
        if (stories_begin(&gpu,prompt)!=n || stories_next(&gpu,piece)!=ids[0]) return 1;
        if (!gpu.lookup.width) return 1;
        for (int i=0;i<7;i++) gpu.tokens[n-7+i]=gpu.tokens[i]=300+i*i;
        gpu.tokens[7]=ids[0];
        gpu.tokens[8]=hit ? ids[1] : ids[1]==403 ? 404 : 403;
        if (stories_next(&gpu,piece)!=ids[1] || gpu.lookup.available!=1+hit) return 1;
        for (int i=2;i<gpu.limit;i++)
            if (stories_next(&gpu,piece)!=ids[i]) return 1;
        if (gpu.rng!=rng || gpu.pending || stories_next(&gpu,piece)) return 1;
    }
    return 0;
}

static int check_cuda(void) {
    if (stories_enable_cuda() || !(gpu.cuda=cuda_story_open())) return 1;
    // Abandon a request with the second chunk in flight, then reuse the worker.
    gpu.limit=32;
    if (stories_begin(&gpu,"hi")!=3 || !gpu.pending) return 1;
    int limits[]={1,7,8,9,64,512};
    s.sampling.temperature=0;
    for (int j=0; j<6; j++) {
        s.limit=gpu.limit=limits[j];
        if (stories_begin(&s,"hi")!=3 || stories_begin(&gpu,"hi")!=3 || gpu.cached!=2) return 1;
        char a[8], b[8];
        for (int i=0; i<=limits[j]; i++) {
            int x=stories_next(&s,a), y=stories_next(&gpu,b);
            if (x<0 || x!=y || (x && strcmp(a,b))) return 1;
            if (!x) break;
        }
        if (gpu.pending || s.position!=gpu.position) return 1;
    }

    // Compare all logits around warp tails and at the final valid KV slot.
    int sizes[]={1,31,32,33,65,512};
    gpu.sampling=s.sampling;
    s.sampling.temperature=gpu.sampling.temperature=0.9;
    for (int j=0; j<6; j++) {
        char prompt[512];
        int n=sizes[j], len=n-1; // The leading space merges with the first I.
        memset(prompt,'I',len);
        prompt[len]=0;
        // Force a cold reference at each length while the GPU extends
        // the prior prompt. Include the last valid KV position.
        s.position=0;
        if (stories_begin(&s,prompt)!=n || stories_begin(&gpu,prompt)!=n ||
            (j && gpu.cached!=sizes[j-1]-1)) return 1;
        for (int i=0; i<512; i++) {
            float ref=s.scratch[600+i], actual=gpu.cuda->logits[i];
            if (!(fabs(actual-ref)<=0.001+0.0001*fabs(ref))) {
                fprintf(stderr,"length %d logit %d CPU %g CUDA %g\n",n,i,(double)ref,(double)actual);
                return 1;
            }
        }
    }
    if (cf_draft_enabled() && (check_pair(32) || check_pair(510))) {
        fprintf(stderr,"CUDA sampled pair diverged at position %d, committed %d rows\n",
                gpu.position,gpu.lookup.available);
        return 1;
    }
    cuda_story_close(gpu.cuda);
    puts("CUDA greedy chunks, sampled lookup, worker reuse and FP32 logits passed");
    return 0;
}

int main(int argc, char **argv) {
    if (stories_load("build/models/stories260K.bin","build/models/tok512.bin")) return 1;
    if (stories_begin(&s,"") != 1) return 2;
    int ids[] = {403,407,261,378,432,383,286,261,376,298,315,421,395,317,426,338};
    char text[1024] = {0};
    for (int i=0; i<16; i++) {
        char piece[8];
        if (stories_next(&s,piece) != ids[i]) return 3;
        strcat(text,piece);
    }
    printf("%s\n",text);
    if (stories_begin(&s,"Once upon a time") != 5 || s.cached!=4) return 4;
    for (int i=4; i<16; i++) {
        char piece[8];
        if (stories_next(&s,piece) != ids[i]) return 5;
    }
    int repeated[]={1,403,407,261,378,432,378,432,378,443};
    if (stories_begin(&s,"Once upon a time, time, time!")!=10 ||
        memcmp(s.tokens,repeated,sizeof(repeated))) return 6;
    int sampled[]={339,414,286,261,268,414,422,395,405,263,415,414,401,396,267,337};
    s.sampling.temperature=0.9;
    s.sampling.top_p=0.95;
    s.sampling.seed=42;
    int k[]={40,64,65,0};
    for (int j=0; j<4; j++) {
        s.sampling.top_k=k[j];
        s.limit=16;
        if (stories_begin(&s,"hi")!=3 || (j && s.cached!=2)) return 7;
        char piece[8];
        for (int i=0; i<16; i++) if (stories_next(&s,piece)!=sampled[i]) return 8;
        if (stories_next(&s,piece)) return 9;
    }
    // Two full attention score rows end immediately before the token IDs.
    for (int i=0;i<512;i++) s.tokens[i]=i;
    for (int i=0;i<512;i++) stories_teacher(&s,i,i==511);
    for (int i=0;i<512;i++)
        if (s.tokens[i]!=i || !isfinite(s.scratch[600+i])) return 10;
    if (argc==2 && !strcmp(argv[1],"--cuda")) return check_cuda();
    if (argc==2 && !strcmp(argv[1],"--cuda-adapter")) {
        static float factors[STORY_PARAMS];
        for (int i=0;i<STORY_PARAMS;i++) factors[i]=(i*17%43-21)*0.004f;
        stories_adapter(factors);
        return check_cuda();
    }
    return 0;
}
