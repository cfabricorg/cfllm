#ifndef CFLLM_REPLAY_H
#define CFLLM_REPLAY_H
// One speculative DeltaNet step, in FP32 elements.
#define RAW_OFFSET 0
#define KEY_OFFSET 8192
#define UPDATE_OFFSET 10240
#define DECAY_OFFSET 14336
#define STEP_FLOATS 14368
#define HISTORY_FLOATS 24576
#define MATRIX_FLOATS 524288
// One warp per 128-column row, four matrix entries per lane.
#define REPLAY_THREADS (MATRIX_FLOATS/4)
#endif
