#ifndef CFLLM_DRAFT_H
#define CFLLM_DRAFT_H
// The extra eight slots hold the uncommitted block without evicting any
// input that may still be read after a rejection.
#define DRAFT_WINDOW 2048
#define DRAFT_CAPACITY 2056
#endif
