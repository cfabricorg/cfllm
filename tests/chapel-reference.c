// Link chpl's library with a renamed CFabric build of the same Chapel source.
#include "reference.h"
#include <stdio.h>
#include <math.h>
#include <string.h>

extern void fabric_flash_delta(const float *, const float *, const float *, const float *,
                               float *, float *, float, float);
extern void fabric_moe_pair(const float *, const float *, float *, float, float, int32_t, int32_t);
extern int32_t cf_draft(const int32_t *, int32_t, int32_t *, int32_t);
extern int32_t fabric_verified_rows(const int32_t *, const int32_t *, int32_t, int32_t, int32_t);
extern int32_t fabric_draft_delay(int32_t *, int32_t, int32_t, int32_t);
extern int32_t fabric_vocab_pages(const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t *);

extern void cf_head(const uint16_t *, const float *, float *, int32_t, int32_t);

extern void cf_batch(const float *, const uint16_t *, float *, int32_t, int32_t, int32_t);

static unsigned seed = 41;
static unsigned sample(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

static int delta_check(void) {
    float q[128],k[128],v[128],a[128],b[128];
    static float state[128*128],native[128*128],fabric[128*128];
    for (int i=0;i<128;i++) {
        q[i]=(i%13-6)/32.f;
        k[i]=(i%7-3)/16.f;
        v[i]=(i%11-5)/8.f;
    }
    for (int i=0;i<128*128;i++) state[i]=(i%23-11)/32.f;
    for (int step=0;step<4;step++) {
        cf_flash_delta(q,k,v,step ? native : state,native,a,.75f,.25f);
        fabric_flash_delta(q,k,v,step ? fabric : state,fabric,b,.75f,.25f);
        for (int j=0;j<128;j++) {
            float qq=0,kk=0,pred=0,sum=0;
            float *row=state+128*j;
            for (int i=0;i<128;i++) {
                qq+=q[i]*q[i];
                kk+=k[i]*k[i];
                pred+=row[i]*k[i];
            }
            float ks=1/sqrtf(kk+1e-6f);
            float delta=(v[j]-pred*ks*.75f)*.25f*ks;
            for (int i=0;i<128;i++) {
                row[i]=row[i]*.75f+delta*k[i];
                if (!(fabsf(row[i]-native[128*j+i])<1e-6f &&
                      fabsf(row[i]-fabric[128*j+i])<1e-6f)) return 1;
                sum+=row[i]*q[i];
            }
            float ref=sum/sqrtf(128*(qq+1e-6f));
            if (!(fabsf(ref-a[j])<1e-6f && fabsf(ref-b[j])<1e-6f)) return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    chpl_library_init(argc, argv);
    chpl__init_dense(0, 0);
    if (delta_check()) { fprintf(stderr,"Delta state mismatch\n"); return 1; }
    puts("chpl, CFabric and C agree on snapshot and in-place delta updates");
    float left[2049], right[2049], native[2049], fabric[2049];
    for (int i=0;i<2049;i++) {
        left[i]=i%23-11;
        right[i]=i%19-9;
    }
    for (int k=0;k<4;k++) {
        cf_moe_pair(left,right,native,0.25f,0.125f,2049,k==0);
        fabric_moe_pair(left,right,fabric,0.25f,0.125f,2049,k==0);
        if (memcmp(native,fabric,sizeof(native))) {
            fprintf(stderr,"Routed sum mismatch after %d pairs\n",k+1);
            return 1;
        }
    }
    puts("chpl and CFabric agree on eight routed contributions");
    chpl__init_gpt_draft(0, 0);
    chpl__init_verify(0, 0);
    chpl__init_shortlist(0, 0);
    chpl__init_gpt_head(0, 0);
    chpl__init_gpt_batch(0, 0);
    // Small binary fractions make the exact result independent of summation order.
    uint16_t weights[7*2880+1];
    float x[4*2880+1], a[4*7], b[4*7];
    for (int i = 0; i < 7*2880+1; i++) weights[i] = 0x3f00 + i%17*8;
    for (int i = 0; i < 4*2880+1; i++) x[i] = (i%13-6)*0.125f;
    const int widths[] = {0, 1, 3, 4, 31, 32, 33, 127, 128, 129, 2880};
    for (size_t i = 0; i < sizeof(widths)/sizeof(*widths); i++) {
        gpt_head(weights+1, x+1, a, 4, widths[i]);
        cf_head(weights+1, x+1, b, 4, widths[i]);
        for (int j = 0; j < 4; j++) if (a[j] != b[j]) {
            fprintf(stderr, "Projection mismatch at width %d, row %d\n", widths[i], j);
            return 1;
        }
        gpt_batch(x+1, weights+1, a, 7, widths[i], 4);
        cf_batch(x+1, weights+1, b, 7, widths[i], 4);
        for (int j = 0; j < 4*7; j++) if (a[j] != b[j]) {
            fprintf(stderr, "Batch mismatch at width %d, token %d, row %d\n", widths[i], j/7, j%7);
            return 1;
        }
    }
    puts("chpl and CFabric agree on single and batched BF16 projections at 11 widths");
    // Two short matches disagree. Adding a third gives the older
    // continuation a majority over the most recent occurrence.
    int32_t conflict[]={10,11,45,91,10,11,46,99,10,11};
    int32_t majority[]={10,11,45,91,10,11,45,88,10,11,46,99,10,11};
    int32_t agree[]={10,11,12,42,43,44,90,10,11,12,42,43,44,99,10,11,12};
    int32_t guess[]={-1,-1,-1};
    if (cf_draft(conflict,10,guess,3)!=0 || guess[0]!=-1 ||
        cf_draft(majority,14,guess,3)!=1 || guess[0]!=45 || guess[1]!=-1 ||
        cf_draft(agree,17,guess,1)!=1 || guess[0]!=42 || guess[1]!=-1 ||
        cf_draft(agree,17,guess,3)!=3 || guess[0]!=42 || guess[1]!=43 || guess[2]!=44)
        return 1;
    agree[12]=45;
    if (cf_draft(agree,17,guess,3)!=1 || guess[0]!=42) return 1;
    int32_t history[4129];
    for (int test = 0; test < 4096; test++) {
        int n = test < 64 ? test : sample() % 4130;
        int period = 1 + sample() % 8;
        int capacity = sample() % 4;
        for (int j = 0; j < n; j++) {
            if (test % 3 == 0) history[j] = sample() % 7;
            else if (test % 3 == 1) history[j] = 10000 + j % period - j / period;
            else history[j] = (int32_t)sample();
        }
        int32_t ref[4] = {-1,-1,-1,-1}, got[4] = {-1,-1,-1,-1};
        int count = gpt_draft(history, n, ref, capacity);
        if (cf_draft(history, n, got, capacity) != count || memcmp(ref, got, sizeof(ref))) {
            fprintf(stderr, "Draft mismatch in case %d (n=%d)\n", test, n);
            return 1;
        }
        got[sample() % 4]++;
        if (fabric_verified_rows(ref,got,count+1,3,5) != cf_verified_rows(ref,got,count+1,3,5)) return 1;
    }
    puts("chpl and CFabric agree on 4096 drafting and verification cases");
    int32_t costs[9]={0}, other[9]={0};
    for (int i=0;i<4096;i++) {
        int width=1+sample()%8, useful=1+sample()%width;
        int us=i%47 ? sample()%120000 : INT32_MAX;
        if (cf_draft_delay(costs,width,useful,us)!=fabric_draft_delay(other,width,useful,us)
            || memcmp(costs,other,sizeof(costs))) return 1;
    }
    puts("chpl and CFabric agree on 4096 adaptive draft decisions");
    for (int test=0;test<256;test++) {
        int32_t hits[1571], ref[1571], got[1571];
        int budget=32+sample()%1540;
        for (int i=0;i<1571;i++) hits[i]=sample()%(test%16+1);
        hits[1540]=hits[1547]=-1;
        if (cf_vocab_pages(hits,1571,budget/2,1562,budget,ref)!=budget ||
            fabric_vocab_pages(hits,1571,budget/2,1562,budget,got)!=budget ||
            memcmp(ref,got,budget*sizeof(int32_t))) return 1;
        int pinned=0;
        for (int i=0;i<budget;i++) pinned+=got[i]==1540 || got[i]==1547;
        if (pinned!=2) return 1;
    }
    puts("chpl and CFabric agree on 256 vocabulary shortlists");
    chpl_library_finalize();
    return 0;
}
