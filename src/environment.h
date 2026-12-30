#ifndef CFLLM_ENVIRONMENT_H
#define CFLLM_ENVIRONMENT_H
#include <stdio.h>
#include <string.h>

// The short index and detailed reference share the same spellings.
// A null name starts a section. Keep alternate values of one name together.
static void environment(int brief) {
    static const struct { const char *name,*text; } rows[]={
        {NULL,"Shared speculative decoding"},
        {"CFLLM_NO_DRAFT=1","Disable shared speculative decoding"},
        {"CFLLM_DRAFT_TRACE=1","Report draft positions and target matches to stderr"},
        {NULL,"Text diffusion (unset to restore defaults)"},
        {"CFLLM_NO_DIFF_GRAPH","Launch packed CUDA denoising layers directly"},
        {"CFLLM_NO_DIFF_CACHE","Recompute the full BD3LM prompt on every terminal chat turn"},
        {NULL,"Gemma 4 (off by default)"},
        {"CFLLM_G4_LEARN=:memory:","Learn draft continuations until exit"},
        {"CFLLM_G4_LEARN=FILE","Learn across runs. Keep prompt, reply and tool IDs private"},
        {"CFLLM_G4_PROFILE=FILE","Accumulate channel activity and token counts"},
        {"CFLLM_G4_ADAPT=1","Adjust CUDA assistant drafts from target corrections"},
        {"CFLLM_G4_KV_HALF=1","Use half precision for the Gemma Metal KV cache"},
        {"CFLLM_G4_TRACE=1","Log draft matches and pass timings to stderr"},
        {NULL,"Flash inference"},
        {"CFLLM_FLASH_NO_DRAFT=1","Disable greedy prompt lookup verification"},
        {"CFLLM_FLASH_TRACE=1","Log lookup positions, matches and verification time"},
        {"CF_PHASE=1","Time CPU prefill phases by chunk"},
        {"CF_POOL_STATS=1","Report pool dispatch, lock and wait times"},
        {NULL,"CUDA and HIP"},
        {"CFLLM_CUDA_STAGED=1","Use staged CUDA transfers instead of mapped weights"},
        {"CFLLM_CUDA_ROUTE=1","Run Qwen4 routing and shared activations on CUDA"},
        {"CFLLM_DISABLE_TILE_PROFILE=1","Ignore the offline Qwen4 CUDA tile profile"},
        {"CFLLM_HIP_EXPERT_CACHE_MIB=N","Qwen4 HIP expert cache in MiB (default 512, 0 disables)"},
        {"CFLLM_HIP_LIBRARY=FILE","Override the build/project.so HIP plugin"},
        {"CFLLM_GPU_KV=0","Disable GPU mirrors of the host KV cache"},
        {"CFLLM_GPU_KV_MIB=N","Set mirror budget in MiB. Zero or above 1/4 of free VRAM disables it"},
        {NULL,"Qwen4 MLX (unset to restore defaults)"},
        {"CFLLM_Q4_MLX_CACHE_RAW=1","Reuse matching raw completion prefixes over 128 tokens on the server"},
        {"CFLLM_Q4_MLX_CHAIN_AT=N","Start chained attention at N positions (default 256)"},
        {"CFLLM_Q4_MLX_CPU_DELTA=1","Run recurrent updates on the CPU"},
        {"CFLLM_Q4_MLX_CPU_HEAD=1","Read back full logits for greedy selection on the CPU"},
        {"CFLLM_Q4_MLX_LOOKUP=1","Verify repeated prompt spans on MLX during greedy decoding"},
        {"CFLLM_Q4_MLX_SPLIT=1","Evaluate MLX separately at projection boundaries"},
        {NULL,"GPT-OSS and Metal (any value enables these flags, unset to disable)"},
        {"CFLLM_GPT_SERIAL","Disable drafting and Metal batching and reply replay"},
        {"CFLLM_GPT_NO_DRAFT","Disable drafting only"},
        {"CFLLM_METAL_BENCH","Require exclusive access among CFLLM Metal sessions"},
        {"CFLLM_METAL_TRACE","Log GPT-OSS draft timings or Flash Metal waits, GPU gaps and locks"},
        {NULL,"Inkling with Strata"},
        {"STRATA_DIR=DIR","Strata checkout directory"},
        {"STRATA_PYTHON=FILE","Python interpreter for the Strata server"},
        {"STRATA_INKLING=FILE","Inkling executable for the selected GPU"},
        {"STRATA_INK_DFLASH2_FIXED=N","Fix the HIP DFlash2 draft window"},
        {NULL,"Paths and router credentials"},
        {"HF_HOME=DIR","Scan DIR/hub for Hugging Face snapshots in list"},
        {"HF_HUB_CACHE=DIR","Scan an additional Hugging Face Hub cache in list"},
        {"OLLAMA_MODELS=DIR","Scan DIR/blobs for local GGUFs in list"},
        {"HOME","Expand ~/ in TOML paths"},
        {"PATH","Find curl for downloads and python3 for Strata"}
    };
    if (!brief) puts("Environment variables");
    int col=0;
    const char *prev="";
    for (int i=0;i<sizeof(rows)/sizeof(*rows);i++) {
        const char *name=rows[i].name;
        if (!brief) {
            if (name) printf("    %-28s %s\n",name,rows[i].text);
            else printf("\n  %s\n",rows[i].text);
        } else if (name) {
            int n=strcspn(name,"=");
            if (strcspn(prev,"=")==n && !strncmp(name,prev,n)) continue;
            if (col+n+1>121) { putchar('\n'); col=0; }
            if (!col) { putchar(' '); col++; }
            printf(" %.*s",n,name);
            col+=n+1;
            prev=name;
        }
    }
    if (brief) putchar('\n');
    else puts("    Each router backend's key_env names its bearer token variable.");
}
#endif
