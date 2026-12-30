#ifndef CFLLM_DENSE_H
#define CFLLM_DENSE_H
void cf_rms_row(const float *,const float *,float *,int,float);
void cf_rotate_halves(float *,const float *,int);
void cf_geglu(float *,const float *,int);
void cf_attend_row(const float *,const float *,const float *,float *,float *,int,int,int,int,int);
void cf_moe_pair(const float *,const float *,float *,float,float,int,int);
void cf_flash_delta(const float *,const float *,const float *,const float *,float *,float *,float,float);
#endif
