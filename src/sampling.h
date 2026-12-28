#ifndef CFLLM_SAMPLING_H
#define CFLLM_SAMPLING_H
typedef struct {
    double temperature, top_p;
    int top_k, seed;
    struct Guide *guide;
} Sampling;

static inline int set_sampling(Sampling *s, int field, double value) {
    if (field==0 && value>=0 && value<=2) s->temperature=value;
    else if (field==1 && value>0 && value<=1) s->top_p=value;
    else if (field==2 && value>=0 && value<=512 && value==(int)value) s->top_k=(int)value;
    else if (field==3 && value>=0 && value<=2147483647 && value==(int)value) s->seed=(int)value;
    else return 1;
    return 0;
}
#endif
