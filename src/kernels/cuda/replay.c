#include "cf_cuda.h"
#include "replay.h"

// Match the delta warp layout. Each lane reuses the saved decay and
// rank-one update across four columns of the same row.
void replay(float *layers, const float *steps, unsigned count, unsigned stride) {
    unsigned tid=__cf_tid();
    unsigned layer=tid/REPLAY_THREADS;
    unsigned local=tid%REPLAY_THREADS;
    unsigned row=local/32, lane=local%32;
    unsigned h=row/128;
    unsigned key=(h/2)*128+lane;
    float *history=layers+layer*(HISTORY_FLOATS+MATRIX_FLOATS);
    float *state=history+HISTORY_FLOATS+row*128+lane;
    const float *base=steps+layer*stride;
    float a=state[0], b=state[32], c=state[64], d=state[96];
    for (unsigned t=0; t<count; t++) {
        const float *s=base+t*STEP_FLOATS;
        const float *k=s+KEY_OFFSET+key;
        float decay=s[DECAY_OFFSET+h], update=s[UPDATE_OFFSET+row];
        a=a*decay+update*k[0];
        b=b*decay+update*k[32];
        c=c*decay+update*k[64];
        d=d*decay+update*k[96];
    }
    state[0]=a;
    state[32]=b;
    state[64]=c;
    state[96]=d;
    // Keep only the last three raw inputs. A short commit retains
    // one or two old values before overwriting the window.
    if (local<8192) {
        float *window=history+3*local;
        const float *last=base+(count-1)*STEP_FLOATS+RAW_OFFSET+local;
        window[0]=count<3 ? window[count] : *(last-2*STEP_FLOATS);
        window[1]=count<2 ? window[2] : *(last-STEP_FLOATS);
        window[2]=*last;
    }
}
