#include "cf_cuda.h"

// One lane owns the same channel for the full tile. History is dilated
// by three, so the next row may depend on an earlier row of this launch.
void ple(float *streams,const float *input,float *current,float *history,
         const float *filter,unsigned *retry,unsigned start,unsigned n) {
    unsigned i=__cf_tid();
    const float *f=filter+i*4;
    float w0=f[0], w1=f[1], w2=f[2], w3=f[3];
    for (unsigned r=0; r<n; r++) {
        unsigned slot=(start+r)%9;
        unsigned index=i+r*8192;
        float value=current[index];
        float dot=w3*value;
        dot+=history[slot*8192+i]*w0;
        dot+=history[((slot+3)%9)*8192+i]*w1;
        dot+=history[((slot+6)%9)*8192+i]*w2;
        history[slot*8192+i]=value;
        // Same degree-eight guard as cf_ple_residual. Commit only when
        // both ends of the residual interval round to the same float.
        double z=dot, a=input[index], v=streams[index];
        double q=z*z;
        double y=z*0.5+q*(0.25+q*(-1.0/48.0+q*(1.0/480.0-q*(17.0/80640.0))));
        double sum=v+(a+y);
        double error=5e-14*(1.0+(a<0 ? -a : a)+(v<0 ? -v : v));
        float lo=sum-error, hi=sum+error;
        int ok=z>=-0.125 && z<=0.125 && lo==hi;
        unsigned mask=cf_cuda_ballot(!ok);
        if (!cf_cuda_lane()) retry[index/32]=mask;
        if (ok) streams[index]=lo;
        else current[index]=dot;
    }
}
