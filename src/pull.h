#ifndef CFLLM_PULL_H
#define CFLLM_PULL_H
#define INK_FILE "Inkling-2-Mini-SQ-15-abliterated.strata"
#define INK_PATH "build/models/" INK_FILE
#define GEMMA_ASSISTANT_PATH "build/models/gemma4-31b-assistant.safetensors"
typedef struct { const char *name,*url,*sha; long bytes; } ModelPin;
// Enumerate the same pinned downloads, including Inkling, without fetching.
const ModelPin *model_pin(int index,char path[1024]);
const ModelPin *bundle_pin(int index,char path[1024],int *complete);
int list_models(int argc,char **argv);
int diffusion_mode(const char *source);
int model_remote(const char *source);
int pull_model(int argc,char **argv);
// Leave local paths untouched. Only explicit remote sources use the cache.
const char *model_path(const char *source,char cache[1024]);
#endif
