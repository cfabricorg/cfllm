#include "cf_cuda.h"
#include "replay.h"

// Each thread owns one matrix entry throughout the accepted prefix.
// The original warp already computed its row's rank-one update scalar.
void replay(float *layers, const float *steps, unsigned count, unsigned stride) {
    unsigned tid=__cf_tid();
    unsigned layer=tid/MATRIX_FLOATS;
    unsigned i=tid%MATRIX_FLOATS;
    unsigned h=i/(128*128);
    unsigned key=(h/2)*128+i%128;
    float *history=layers+layer*(HISTORY_FLOATS+MATRIX_FLOATS);
    float *state=history+HISTORY_FLOATS;
    const float *base=steps+layer*stride;
    float value=state[i];
    for (unsigned t=0; t<count; t++) {
        const float *s=base+t*STEP_FLOATS;
        value=value*s[DECAY_OFFSET+h]+s[UPDATE_OFFSET+i/128]*s[KEY_OFFSET+key];
    }
    state[i]=value;
    // The convolution window contains the three most recent raw inputs.
    if (i<8192) {
        float *window=history+3*i;
        for (unsigned t=0; t<count; t++) {
            window[0]=window[1];
            window[1]=window[2];
            window[2]=base[t*STEP_FLOATS+RAW_OFFSET+i];
        }
    }
}
