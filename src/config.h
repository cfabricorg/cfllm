#ifndef CFLLM_CONFIG_H
#define CFLLM_CONFIG_H
#include "sampling.h"
enum { DEVICE_AUTO=-1, DEVICE_CPU, DEVICE_CUDA, DEVICE_HYBRID, DEVICE_METAL, DEVICE_HIP };
enum { PROFILE_DEFAULT, PROFILE_QWEN3, PROFILE_GEMMA4, PROFILE_INKLING, PROFILE_CATALOG };
enum { DEFAULT_WORKERS=4, MAX_WORKERS=64 };
enum { CHAT_ONLY, DECISION_ONLY, CHAT_DECISIONS, PINNED_DECISIONS };
enum { ROUTE_PRIORITY=1, ROUTE_ROUND_ROBIN, ROUTE_ADAPTIVE };
typedef struct {
    char name[64],url[512],model[192],key_env[128],match[128];
    int tools,fallback,max_bytes,timeout,drop_effort,systemone;
} Provider;
typedef struct {
    Sampling sampling;
    int strategy;
    Provider providers[16];
    int profile, raw, native_ink;
    int port, workers, warmup, max_body, idle, count;
    int flash,thinking;
    long memory_bytes;
    int upstream[16], gptoss, strata, ollama;
    int max_reasoning_tokens;
    char reasoning_effort[8];
    int drop_caps;
    int snapshot, token, threads, device, context, dflash, draft_vocab, mtp, cuda_blocking, expert_mass;
    int tensor_cores;
    int learn_set;
    char learn[1024],learn_from[1024];
    char draft[1024];
    char weights[1024], tokenizer[1024];
    char system[16384];
} Config;
typedef struct {
    char output[1024],flags[7][16],values[7][32];
    int count;
} DiffProfile;
int read_diffusion_profile(const char *file,DiffProfile *profile);
int read_model_profile(const char *file,Config *cfg);
int read_config(const char *file, Config *cfg);
int set_gpt_effort(Config *cfg, const char *level);
#endif
