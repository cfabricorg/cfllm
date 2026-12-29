#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../src/kernels/qwen4.h"

static float input[25000], affine[25000], output[25000];

static int close_enough(float got, double expected) {
    if (fabs(got - expected) <= 0.00002 * (1.0 + fabs(expected))) return 1;
    printf("mismatch %.9g vs %.9g\n", (double)got, expected);
    return 0;
}

static int check(int n, int groups, int shared) {
    int width = n * groups;
    int sx = width + 3, sy = width + 5;
    Rows x = {input, 3*sx, sx}, y = {output, 3*sy, sy};
    for (int i = 0; i < 3*sy; i++) output[i] = 12345;
    if (qwen4_norm(x, affine, shared ? n : width, y, 3, width, groups, 1e-6f)) return 1;
    for (int r = 0; r < 3; r++) {
        for (int g = 0; g < groups; g++) {
            int k = r*sx + g*n;
            double sum = 0;
            for (int i = 0; i < n; i++) sum += (double)input[k+i]*input[k+i];
            for (int i = 0; i < n; i++) {
                double w = affine[shared ? i : g*n+i];
                double expected = input[k+i]*(1.0+w)/sqrt(sum/n+1e-6);
                if (!close_enough(output[r*sy+g*n+i], expected)) return 2;
            }
        }
        for (int i = width; i < sy; i++) if (output[r*sy+i] != 12345) return 3;
    }
    if (qwen4_silu(x, y, 3, width, 4)) return 4;
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < width; i++) {
            double z = input[r*sx+i]/4.0;
            if (!close_enough(output[r*sy+i], z/(1+exp(-z)))) return 5;
        }
    }
    Rows w = {affine, 3*sx, sx}, out = {output, 9, 3};
    if (qwen4_linear(x,w,out,3,width,3)) return 6;
    for (int r = 0; r < 3; r++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0;
            for (int i = 0; i < width; i++) sum += (double)input[r*sx+i]*affine[j*sx+i];
            if (!close_enough(output[3*r+j], sum)) return 7;
        }
    }
    y.count = width-1;
    if (!qwen4_norm(x,affine,width,y,1,width,groups,1e-6f)) return 8;
    if (!qwen4_silu(x,y,1,width,4)) return 9;
    return 0;
}

static int test_swiglu(void) {
    int sizes[]={1,511,512,2048,6144,24576};
    for (int t=0; t<6; t++) {
        int n=sizes[t];
        for (int i=0; i<n+2; i++) output[i]=input[i];
        cf_swiglu(output+1,affine+1,n);
        if (output[0]!=input[0] || output[n+1]!=input[n+1]) return 1;
        for (int i=1; i<=n; i++)
            if (!close_enough(output[i],input[i]/(1+exp(-input[i]))*affine[i])) return 1;
    }
    return 0;
}

static int test_bf16(void) {
    static unsigned short w[10241];
    double ref=0;
    for (int i=0; i<10240; i++) {
        union { unsigned bits; float value; } u;
        u.value=affine[i];
        w[i+1]=u.bits>>16;
        ref+=input[i]*affine[i];
        int n=i+1;
        if ((n<=33 || n==2048 || n==8192 || n==10240) &&
            !close_enough(cf_bf16_dot(input,w+1,n),ref)) return 1;
    }
    return cf_bf16_dot(input,w,0)!=0;
}

static int test_packed(void) {
    unsigned char data[127*8], scales[127];
    float x[16], y[127];
    for (int i=0; i<127; i++) {
        scales[i]=i;
        for (int j=0; j<8; j++) data[i*8+j]=2*j+16*(2*j+1);
    }
    for (int col=0; col<16; col++) {
        for (int i=0; i<16; i++) x[i]=i==col;
        if (qwen4_nvfp4(data,scales,0.25f,x,y,127,16)) return 1;
        int e=col%8/2;
        double value=e ? (1+0.5*(col%2))*pow(2,e-1) : 0.5*(col%2);
        if (col>=8) value=-value;
        for (int i=0; i<127; i++) {
            double scale=i<8 ? i/512.0 : (1+(i%8)/8.0)*pow(2,i/8-7);
            if (y[i]!=value*scale*0.25) return 1;
        }
    }
    scales[0]=127;
    return !qwen4_nvfp4(data,scales,1,x,y,127,16);
}

static int test_values(void) {
    static float values[512*512];
    float scores[512], y[258];
    int lengths[]={1,17,257,512};
    for (int i=0; i<512*512; i++) values[i]=(i%53-26)*0.043f;
    for (int i=0; i<512; i++) scores[i]=1000.0f-(i%13)*0.27f;
    scores[2]=-1000;
    for (int k=0; k<4; k++) {
        int n=lengths[k];
        double mass=0, energy=0;
        for (int t=0; t<n; t++) {
            mass+=exp(scores[t]-1000.0);
            energy+=input[t]*input[t];
        }
        if (!close_enough(cf_energy(input,n),energy)) return 1;
        for (int head=0; head<512; head+=256) {
            y[0]=y[257]=17;
            cf_attention_values(scores,values+head,affine,y+1,n,1000);
            if (y[0]!=17 || y[257]!=17) return 1;
            for (int j=0; j<256; j++) {
                double ref=0;
                for (int t=0; t<n; t++)
                    ref+=exp(scores[t]-1000.0)*values[t*512+head+j];
                if (!close_enough(y[j+1],ref/mass/(1+exp(-affine[j])))) return 1;
            }
            int rows[512];
            for (int t=0; t<n; t++) rows[t]=511-t;
            cf_sparse_values(scores,values+head,affine,y+1,rows,n,1000);
            if (y[0]!=17 || y[257]!=17) return 1;
            for (int j=0; j<256; j++) {
                double ref=0;
                for (int t=0; t<n; t++)
                    ref+=exp(scores[t]-1000.0)*values[rows[t]*512+head+j];
                if (!close_enough(y[j+1],ref/mass/(1+exp(-affine[j])))) return 1;
            }
        }
    }
    return 0;
}

static int test_delta(void) {
    static float state[16384];
    static double ref[16384];
    float q[128], k[128], v[128], z[128], w[128], out[128];
    double y[128];
    for (int step=0; step<5; step++) {
        double qq=1e-6, kk=1e-6, ss=0;
        for (int i=0; i<128; i++) {
            q[i]=input[step*57+i];
            k[i]=affine[step*61+i];
            v[i]=input[step*63+i];
            z[i]=input[step*69+i];
            w[i]=affine[i];
            qq+=q[i]*q[i];
            kk+=k[i]*k[i];
        }
        cf_delta_head(q,k,v,z,w,state,out,0.875f,0.625f);
        for (int i=0; i<128; i++) {
            double pred=0;
            for (int j=0; j<128; j++) {
                ref[i*128+j]*=0.875;
                pred+=ref[i*128+j]*k[j]/sqrt(kk);
            }
            y[i]=0;
            for (int j=0; j<128; j++) {
                int p=i*128+j;
                ref[p]+=(v[i]-pred)*0.625*k[j]/sqrt(kk);
                if (!(fabs(state[p]-ref[p])<1e-5)) return 1;
                y[i]+=ref[p]*q[j]/sqrt(qq*128);
            }
            ss+=y[i]*y[i];
        }
        for (int i=0; i<128; i++) {
            double expected=y[i]*w[i]/sqrt(ss/128+1e-6)/(1+exp(-z[i]));
            if (!(fabs(out[i]-expected)<1e-5)) return 1;
        }
    }
    return 0;
}

extern void cf_gemma_group(const float *,const float *,float *,int,float);
static int packed_norm(void) {
    unsigned short w[2050];
    float unpacked[2050],ref[2050];
    for (int i=0; i<2050; i++) {
        w[i]=(i&1 ? 0x3e00 : 0xbe00)+(i%397);
        union { unsigned u; float f; } bits;
        bits.u=(unsigned)w[i]<<16;
        unpacked[i]=bits.f;
    }
    int lengths[]={1,3,7,8,9,15,16,17,127,128,255,256,2047,2048};
    for (int j=0; j<sizeof(lengths)/sizeof(lengths[0]); j++) {
        int n=lengths[j];
        output[0]=output[n+1]=12345;
        cf_gemma_group(input+1,unpacked+1,ref,n,1e-6f);
        cf_gemma_bf16(input+1,w+1,output+1,n,1e-6f);
        for (int i=0; i<n; i++) if (output[i+1]!=ref[i]) return 1;
        if (output[0]!=12345 || output[n+1]!=12345) return 1;
    }
    return 0;
}

// Include both endpoints of the polynomial, their neighbors, large
// inputs, and residuals that almost cancel the activation.
static int test_ple_residual(void) {
    float x[2049], a[2049], z[2049], expected[2049];
    for (int pass=0; pass<3; pass++) {
        for (int i=0; i<2049; i++) {
            z[i]=(i-1024)*(pass==2 ? 0.125f : 1.0f/4096);
            a[i]=pass==1 ? 0.0f : (i%37-18)*0.03125f;
            double y=z[i]/(1+exp(-z[i]));
            x[i]=pass==1 ? -y : (i%29-14)*0.125f;
            expected[i]=x[i]+(a[i]+y);
        }
        cf_ple_residual(x,a,z,2049);
        if (memcmp(x,expected,sizeof(x))) return 1;
    }
    // Test the adjacent FP32 values at both cutoffs, signed zero,
    // subnormals and nonfinite inputs. NaN payloads may differ.
    const unsigned bits[]={0x3dffffff,0x3e000000,0x3e000001,
                           0xbdffffff,0xbe000000,0xbe000001,
                           0,0x80000000,1,0x80000001,
                           0x7f800000,0xff800000,0x7fc00000};
    int n=sizeof(bits)/sizeof(bits[0]);
    memcpy(z,bits,sizeof(bits));
    for (int i=0; i<n; i++) {
        x[i]=a[i]=-0.0f;
        expected[i]=x[i]+(a[i]+z[i]/(1+exp(-z[i])));
    }
    cf_ple_residual(x,a,z,n);
    for (int i=0; i<n; i++) {
        if (isnan(expected[i]) && isnan(x[i])) continue;
        if (memcmp(x+i,expected+i,sizeof(float))) return 1;
    }
    return 0;
}

int main(void) {
    if (test_ple_residual()) { puts("PLE residual mismatch"); return 15; }
    int sizes[] = {1, 3, 7, 8, 15, 16, 17, 31, 33, 257, 512, 2048};
    for (int i = 0; i < 25000; i++) {
        input[i] = (i%37 - 18)*0.125f;
        affine[i] = (i%23 - 11)*0.0625f;
    }
    for (int i = 0; i < 12; i++) {
        for (int shared = 0; shared < 2; shared++) {
            int rc = check(sizes[i],4,shared);
            if (rc) { printf("failed n=%d shared=%d check=%d\n", sizes[i], shared, rc); return rc; }
        }
    }
    if (test_swiglu()) { puts("Draft SwiGLU mismatch"); return 14; }
    if (packed_norm()) { puts("Packed normalization mismatch"); return 14; }
    if (test_bf16()) { puts("BF16 mismatch"); return 13; }
    if (test_packed()) { puts("NVFP4 mismatch"); return 10; }
    if (test_delta()) { puts("Gated delta mismatch"); return 11; }
    if (test_values()) { puts("Attention value or energy mismatch"); return 12; }
    puts("NVFP4 encodings and five recurrent state updates passed");
    printf("Qwen4 FP32 kernels passed 24 cases\n");
    return 0;
}
