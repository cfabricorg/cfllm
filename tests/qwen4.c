#include "../src/models/safetensors.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static double bf16(const Tensor *t, long i) {
    const unsigned char *b=(const unsigned char *)t->data+2*i;
    unsigned bits=((unsigned)b[1]<<24) | ((unsigned)b[0]<<16);
    float x;
    memcpy(&x,&bits,4);
    return x;
}

static double dot(const Tensor *t, int row, double *x) {
    double sum=0;
    for (long i=0; i<t->shape[1]; i++) sum+=x[i]*bf16(t,row*t->shape[1]+i);
    return sum;
}

#define PREFIX "model.language_model.layers.0.attn_hyper_connection."
static int compare(TensorFile *f, long token) {
    Tensor emb,norm,down,up,inject;
    if (tensor_get(f,"model.language_model.embed_tokens.weight",&emb) ||
        tensor_get(f,PREFIX "hc_norm.weight",&norm) ||
        tensor_get(f,PREFIX "input_mix_weight_down.weight",&down) ||
        tensor_get(f,PREFIX "input_mix_weight_up.weight",&up) ||
        tensor_get(f,PREFIX "block_inject_weight.weight",&inject)) return 1;
    float got[2048], inj[4];
    if (qwen4_first_mix(f,emb.shape[0],token,got,inj)) return 1;
    double sum=0, x[8192], h[256];
    for (int i=0; i<2048; i++) {
        double v=bf16(&emb,token*2048+i);
        sum+=v*v;
    }
    for (int i=0; i<8192; i++)
        x[i]=bf16(&emb,token*2048+i%2048)*(1+bf16(&norm,i))/sqrt(sum/2048+1e-6);
    for (int i=0; i<256; i++) {
        double z=dot(&down,i,x)/4;
        h[i]=z/(1+exp(-z));
    }
    for (int i=0; i<4; i++) {
        double y=dot(&inject,i,x);
        if (!(fabs(inj[i]-y)<1e-4*(1+fabs(y)))) return 1;
    }
    double peak=0;
    for (int i=0; i<2048; i++) {
        double y=0;
        for (int j=i; j<8192; j+=2048) y+=x[j]/(1+exp(-dot(&up,j,h)));
        double error=fabs(y/4-got[i]);
        if (!(error<0.0001)) return 1;
        if (error>peak) peak=error;
    }
    printf("token=%ld max attention input error vs FP64 %.8g\n",token,peak);
    return 0;
}

int main(int argc, char **argv) {
    TensorFile f;
    if (argc!=2 || tensor_open(&f,argv[1],0)) return 1;
    int bad=compare(&f,42) || compare(&f,10001);
    tensor_close(&f);
    return bad;
}
