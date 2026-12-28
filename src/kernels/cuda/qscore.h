#ifndef CFLLM_QSCORE_H
#define CFLLM_QSCORE_H

#ifdef QSCORE_HALF_WARP
#define LANES 16
#define KEY_LANE (lane%16)
#define EXTRA_KEY(I) \
    float k##I##_4=key##I[64], k##I##_5=key##I[80]; \
    float k##I##_6=key##I[96], k##I##_7=key##I[112]
#define EXTRA_STEPS STEP(4); STEP(5); STEP(6); STEP(7);
#else
#define LANES 32
#define KEY_LANE lane
#define EXTRA_KEY(I)
#define EXTRA_STEPS
#endif

// A warp scores four adjacent keys. Clamp the loads of unused warps
// and columns to the last valid key. Each row guards its own stores.
#define LOAD_KEY(I) \
    unsigned g##I=group+I; \
    unsigned sel##I=g##I<groups ? g##I : groups-1; \
    const float *key##I=keys+sel##I*128+KEY_LANE; \
    float k##I##_0=key##I[0], k##I##_1=key##I[LANES]; \
    float k##I##_2=key##I[2*LANES], k##I##_3=key##I[3*LANES]; \
    EXTRA_KEY(I)

// Load each query channel once. Keep the four independent dot products
// in the original order so score ties still select the same groups.
#define STEP(J) do { \
    float x=p[(J)*LANES]; \
    v0+=x*k0_##J; v1+=x*k1_##J; v2+=x*k2_##J; v3+=x*k3_##J; \
} while (0)

#define DOT(HEAD,S0,S1,S2,S3) do { \
    const float *p=query+(HEAD)*128; \
    float v0=0, v1=0, v2=0, v3=0; \
    STEP(0); STEP(1); STEP(2); STEP(3); \
    EXTRA_STEPS \
    REDUCE(v0,S0); REDUCE(v1,S1); REDUCE(v2,S2); REDUCE(v3,S3); \
} while (0)

#endif
