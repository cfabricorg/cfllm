#include "cf_cuda.h"
#include "ggvalue.h"

// Embedding, compact residual addition or gather of masked rows.
void diffpoint(float *out,const float *src,const int *index,unsigned type,unsigned op) {
    unsigned i=__cf_tid();
    if (op==0) {
        const unsigned char *w=(const unsigned char *)src;
        out[i]=gg_value(w+index[i/1024]*gg_row_bytes(type,1024),type,i%1024);
    } else if (op==1) out[i]+=src[i];
    else out[i]=src[index[i/1024]*1024+i%1024];
}
