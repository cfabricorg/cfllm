#include "cf_cuda.h"
#include "ggvalue.h"

// Pack eight rows by 16 columns in warp operand order at model load.
// A lane owns four consecutive channel values from the same 16-wide group.
void diffpack(const unsigned char *w,unsigned long *packed,unsigned cols,unsigned type) {
    unsigned lane=cf_cuda_lane(),tile=__cf_tid()/32;
    unsigned row=tile/(cols/16)*8+lane/4;
    unsigned j=(tile%(cols/16)/4)*64+lane%4*16+tile%4*4;
    unsigned long pair;
    if (type==GG_BF16) {
        const unsigned short *p=(const unsigned short *)w+(unsigned long)row*cols;
        pair=cf_cuda_load_f32x2((const float *)(p+j));
    } else {
        const unsigned char *p=w+(unsigned long)row*(cols/32*18);
        float a=gg_value(p,GG_Q4_0,j),b=gg_value(p,GG_Q4_0,j+1);
        float c=gg_value(p,GG_Q4_0,j+2),d=gg_value(p,GG_Q4_0,j+3);
        pair=cf_cuda_pack_f16(a,b)|((unsigned long)cf_cuda_pack_f16(c,d)<<32);
    }
    packed[__cf_tid()]=pair;
}
