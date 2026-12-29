#ifndef CFLLM_CONTINUATION_H
#define CFLLM_CONTINUATION_H

// Ordered token IDs are sensitive. Only the opt-in learner stores them.
enum { CF_EXAMPLES=64, CF_PREFIX=128, CF_SEQUENCE=512, CF_BUCKETS=65536 };
typedef struct {
    int prompt,n;
    int ids[CF_SEQUENCE];
} CfExample;
typedef struct {
    // Preserve the Gemma CF4DATA1 snapshot layout. Unused in RAM.
    char magic[8];
    unsigned char sample[32];
    int count,next;
    CfExample examples[CF_EXAMPLES];
} CfReplay;
typedef struct CfContinuations {
    CfReplay replay;
    int head[CF_BUCKETS],link[CF_EXAMPLES*CF_SEQUENCE];
} CfContinuations;

// Bulk import may append many turns and fit once on the final window.
void cf_replay_append(CfReplay *r,const int *ids,int prompt,int generated);

// Initialize to zero. Rebuild the index after loading an existing replay.
void cf_continuations_fit(CfContinuations *l);
void cf_continuations_save(CfContinuations *l,const int *ids,int prompt,int generated);
// end points just past n previous IDs. A negative result means abstain.
int cf_continuations_predict(const CfContinuations *l,const int *end,int n);
#endif
