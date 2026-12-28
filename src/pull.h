#ifndef CFLLM_PULL_H
#define CFLLM_PULL_H
int pull_model(int argc,char **argv);
// Leave local paths untouched. Only explicit remote sources use the cache.
const char *model_path(const char *source,char cache[1024]);
#endif
