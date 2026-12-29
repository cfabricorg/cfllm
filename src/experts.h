#ifndef CFLLM_EXPERTS_H
#define CFLLM_EXPERTS_H
// Only installed for one offline prompt. The observer consumes the ID
// slice before the decoder reuses the current row or device workspace.
typedef void (*ExpertProbe)(int layer,int token,const int *ids,int count);
extern ExpertProbe expert_probe;
int inspect_experts(int argc,char **argv);
#endif
