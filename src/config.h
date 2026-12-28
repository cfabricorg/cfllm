#ifndef CFLLM_CONFIG_H
#define CFLLM_CONFIG_H
typedef struct {
    int port, workers, max_body, idle, count;
    int upstream[16];
    char weights[1024], tokenizer[1024];
} Config;
int read_config(const char *file, Config *cfg);
#endif
