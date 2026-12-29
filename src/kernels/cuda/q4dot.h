// Each group of eight lanes expands a pair of 32-value Q4_K groups.
// Round the odd product first to match ggproject's scalar pair FMA.
#define CODE(a) (cf_cuda_uint_as_float(0x4b000000u|(a))-8388608.0f)
#define TWO(v,a,b) (cf_cuda_uint_as_float((v)>>32)*(b)+cf_cuda_uint_as_float(v)*(a))

static inline float q4dot(const unsigned char *block,unsigned g,const unsigned char *s,unsigned q,
                          unsigned long long x0,unsigned long long x1,
                          unsigned long long x2,unsigned long long x3) {
    unsigned a=*(const unsigned short *)s,b=*(const unsigned short *)(s+4),z=*(const unsigned short *)(s+8);
    unsigned scales=g<4 ? a&0x3f3f : (z&0x0f0f)|((a&0xc0c0)>>2);
    unsigned mins=g<4 ? b&0x3f3f : ((z>>4)&0x0f0f)|((b&0xc0c0)>>2);
    unsigned pair=*(const unsigned *)block;
    float d=cf_cuda_from_f16(pair),dm=-cf_cuda_from_f16(pair>>16);
    float r0=d*CODE(scales&255),r1=d*CODE(scales>>8);
    float m0=dm*CODE(mins&255),m1=dm*CODE(mins>>8);
    float w0=r0*CODE(q&15)+m0,w1=r0*CODE((q>>8)&15)+m0;
    float w2=r0*CODE((q>>16)&15)+m0,w3=r0*CODE((q>>24)&15)+m0;
    float w4=r1*CODE((q>>4)&15)+m1,w5=r1*CODE((q>>12)&15)+m1;
    float w6=r1*CODE((q>>20)&15)+m1,w7=r1*CODE(q>>28)+m1;
    return TWO(x0,w0,w1)+TWO(x1,w2,w3)+TWO(x2,w4,w5)+TWO(x3,w6,w7);
}
