#include "cf_cuda.h"
#include "ggvalue.h"

#ifdef CF_CUDA_HAS_F16X2
// Place adjacent nibbles in matching positions of two halfwords.
// Each lane owns 16 consecutive codes from one Q4_0 scale block.
static inline unsigned interleave(const unsigned short *p,unsigned shift) {
    unsigned x=(p[0]|((unsigned)p[1]<<16))>>shift;
    return (x&15)|((x>>12)&240)|((x<<8)&0xf0000)|((x>>4)&0xf00000);
}
#endif

// Pack eight rows by 16 columns in warp operand order at model load.
// A lane owns four consecutive channel values from the same 16-wide group.
void diffpack(const unsigned char *w,unsigned long *packed,unsigned cols,unsigned type) {
    unsigned lane=cf_cuda_lane(),tile=__cf_tid()/32;
#ifdef CF_CUDA_HAS_F16X2
    if (type==GG_Q4_0) {
        // Four warps fill one 32 x 64 tile. Neighboring lanes own the
        // two halves of one Q4_0 block and share a single scale.
        unsigned group=tile/4,fragment=tile%4;
        unsigned row=group/(cols/64)*32+fragment*8+lane/4;
        unsigned block=group%(cols/64)*2+lane%4/2;
        const unsigned short *p=(const unsigned short *)w+(row*(cols/32)+block)*9;
        unsigned shift=(lane%2)*4;
        unsigned a=interleave(p+1,shift)|(interleave(p+3,shift)<<8);
        unsigned b=interleave(p+5,shift)|(interleave(p+7,shift)<<8);
        packed+=144*group;
        packed[fragment*32+lane]=a|((unsigned long)b<<32);
        if (!(lane%2)) ((unsigned short *)(packed+128))[lane/2*4+fragment]=p[0];
        return;
    }
#endif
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
