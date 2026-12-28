#include "../src/kernels/hip.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" HipProject cfllm_hip_init();

static unsigned short bf16(float x) {
    unsigned bits;
    memcpy(&bits,&x,4);
    return bits>>16;
}

static float widen(unsigned short x) {
    unsigned bits=(unsigned)x<<16;
    float y;
    memcpy(&y,&bits,4);
    return y;
}

int main(int argc,char **) {
    HipProject run=cfllm_hip_init();
    if (!run) return 1;
    const bool bench=argc>1;
    // Four unrolled wave strides repeated four times plus three tail lanes.
    int rows=bench ? 8192 : 19, cols=bench ? 2048 : 515;
    std::vector<unsigned short> w(rows*cols), z((rows/2)*cols);
    std::vector<float> x(8*cols), a(8*rows+1), b(8*(rows/2)+1);
    for (size_t i=0;i<w.size();i++) w[i]=bf16(sinf(i*0.131f)*0.1f);
    for (size_t i=0;i<z.size();i++) z[i]=bf16(cosf(i*0.073f)*0.05f);
    CudaOutput ops[]={{w.data(),a.data(),rows,cols},{z.data(),b.data(),rows/2,cols}};
    for (int n=1;n<=8;n++) {
        for (size_t i=0;i<x.size();i++) x[i]=cosf(i*0.033f+n);
        for (auto &op:ops) op.out[n*op.rows]=1234;
        if (run(n,x.data(),ops,2)) return 1;
        for (auto &op:ops) {
            if (op.out[n*op.rows]!=1234) return 1;
            for (int t=0;t<n;t++) for (int r=0;r<op.rows;r++) {
                double ref=0;
                for (int k=0;k<cols;k++)
                    ref+=(double)x[t*cols+k]*widen(((const unsigned short *)op.weights)[r*cols+k]);
                float got=op.out[t*op.rows+r];
                if (!(fabs(got-ref)<=2e-5+2e-5*fabs(ref))) {
                    fprintf(stderr,"batch %d token %d row %d: %g vs %g\n",n,t,r,got,ref);
                    return 1;
                }
            }
        }
        if (bench) {
            using Clock=std::chrono::steady_clock;
            auto start=Clock::now();
            for (int i=0;i<100;i++) if (run(n,x.data(),ops,2)) return 1;
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/100;
            printf("batch %d: %.2f us/group, %.2f tokens/s (projection only)\n",n,us,1e6*n/us);
        }
    }
    puts("Grouped BF16 projections passed for batches 1..8");
}
