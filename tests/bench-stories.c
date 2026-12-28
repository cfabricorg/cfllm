// Measure complete requests, including tokenization and waiting for the GPU.
// The first request runs before warmup. Model and device setup are separate.
#include "../src/models/stories.h"
#include "../src/kernels/cuda.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

static Story s;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

static int measure(const char *prompt, int limit, int trials) {
    double times[7];
    s.limit=limit;
    for (int j=0; j<trials; j++) {
        int rounds=trials==1 ? 1 : 8;
        double start=now();
        for (int r=0; r<rounds; r++) {
            if (stories_begin(&s,prompt)<0) return 1;
            char piece[8];
            for (int n=0; n<limit; n++) if (stories_next(&s,piece)<=0) return 1;
            if (s.pending) return 1;
        }
        double elapsed=(now()-start)/rounds;
        int i=j;
        while (i && times[i-1]>elapsed) {
            times[i]=times[i-1];
            i--;
        }
        times[i]=elapsed;
    }
    if (limit==1) {
        printf("warm prefill  %d prompt tokens  %.3f ms to first token\n",
               s.position-1,times[trials/2]*1000);
    } else {
        printf("%s %s  %d prompt + %d generated  %.3f ms  %.0f tok/s",
               trials==1 ? "first" : "warm",s.sampling.temperature ? "top-40" : "greedy",
               s.position-limit,limit,times[trials/2]*1000,limit/times[trials/2]);
        if (trials>1) printf(" (%.0f..%.0f)",limit/times[trials-1],limit/times[0]);
        puts("");
    }
    return 0;
}

int main(int argc, char **argv) {
    int cuda=argc==2 && !strcmp(argv[1],"--cuda");
    double start=now();
    if (stories_load("build/models/stories260K.bin","build/models/tok512.bin")) return 1;
    if (cuda && (stories_enable_cuda() || !(s.cuda=cuda_story_open()))) return 1;
    printf("%s load and setup %.3f ms\n",cuda ? "CUDA" : "CPU",(now()-start)*1000);
    if (measure("hi",64,1) || measure("hi",64,7) || measure("hi",256,7)) return 1;
    char prompt[256]={0};
    for (int i=0; i<8; i++) strcat(prompt,"Once upon a time ");
    if (measure(prompt,1,7)) return 1;
    s.sampling.temperature=0.9;
    s.sampling.top_p=0.95;
    s.sampling.top_k=40;
    s.sampling.seed=42;
    if (measure("hi",64,7)) return 1;
    cuda_story_close(s.cuda);
    return 0;
}
