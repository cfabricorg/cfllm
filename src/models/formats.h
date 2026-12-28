#ifndef CFLLM_FORMATS_H
#define CFLLM_FORMATS_H
typedef struct {
    char vocab[512][8];
    float scores[512];
    float data[264128];
    int seen[47], output;
    const float *head;
} StoryPack;
int story_tensor(StoryPack *p, const char *name, const void *data, long rows, long cols, int hf);
int story_finish(StoryPack *p);
int inspect_gptoss(const char *path);
int gguf(const char *path, StoryPack *pack);
int safetensors(const char *path, StoryPack *pack);
#endif
