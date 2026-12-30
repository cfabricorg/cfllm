#ifndef CFLLM_Q4_MLX_H
#define CFLLM_Q4_MLX_H
#include "q4-backend.h"
typedef Q4Backend Q4MLX;
#ifdef __cplusplus
extern "C"
#endif
const Q4MLX *q4_mlx_init(void);
#endif
