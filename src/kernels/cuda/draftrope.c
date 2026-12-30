#include "scratch.h"
#include <math.h>

// Each token has 16 query and two key heads. The host supplies the
// same cached angles to all five layers. Each lane owns one rotary pair.
#define SQUARE(I) { float v=x[lane+(I)*8]; sum+=v*v; }
void draftrope(float *queries,float *keys,const float *qnorm,const float *knorm,
               const float *cosine,const float *sine) {
    unsigned head=cf_cuda_block(), lane=cf_cuda_thread();
    unsigned row=head/18, h=head%18;
    float *x;
    const float *scale;
    if (!queries) {
        // Committed features provide two keys in each of five layers
        // and no query heads. The views hold key and norm pointer pairs.
        const unsigned long *views=(const unsigned long *)keys;
        row=head/10;
        unsigned layer=head%10/2;
        x=(float *)views[2*layer]+row*256+(head%2)*128;
        scale=(const float *)views[2*layer+1];
    } else if (h<16) {
        x=queries+row*2048+h*128;
        scale=qnorm;
    } else {
        x=keys+row*256+(h-16)*128;
        scale=knorm;
    }
    float *s=SHARED_FLOATS(8);
    if (lane<8) {
        float sum=0;
        SQUARE(0); SQUARE(1); SQUARE(2); SQUARE(3);
        SQUARE(4); SQUARE(5); SQUARE(6); SQUARE(7);
        SQUARE(8); SQUARE(9); SQUARE(10); SQUARE(11);
        SQUARE(12); SQUARE(13); SQUARE(14); SQUARE(15);
        s[lane]=sum;
    }
    cf_cuda_barrier();
    if (!lane) {
        float a=s[0]+s[4], b=s[1]+s[5], c=s[2]+s[6], d=s[3]+s[7];
        s[0]=1.0/sqrt(((a+b)+(c+d))/128.0f+1e-6);
    }
    cf_cuda_barrier();
    float a=x[lane]*s[0]*scale[lane], b=x[lane+64]*s[0]*scale[lane+64];
    float co=cosine[row*64+lane], si=sine[row*64+lane];
    x[lane]=a*co-b*si;
    x[lane+64]=b*co+a*si;
}
