#ifndef CFLLM_EXPERTS_H
#define CFLLM_EXPERTS_H
// Only installed for one offline prompt. The observer consumes the ID
// slice before the decoder reuses the current row or device workspace.
typedef void (*ExpertProbe)(int position,int layer,int token,const int *ids,const float *weights,int count);
extern ExpertProbe expert_probe;
typedef struct {
    int active,top;
    int masked[256];
    unsigned char drop[256][256];
} ExpertPolicy;
// Fixed before starting any decoder workers.
extern ExpertPolicy expert_policy;
int expert_configure(const char *source,const char *drop,const char *top);
int inspect_experts(int argc,char **argv);
#endif
