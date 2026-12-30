// Private to qwen4.c. The target owns the vocabulary, clean state and
// quantized experts. Only dense projections have separate draft weights.
enum { BD_MASK=248077, BD_K=16 };
typedef struct {
    Tensor attn[4], mlp[5];
    const void *packed[2];
    float filter[7*8192], calibration[64];
} BDLayer;

typedef struct {
    Tensor wh,we,wx,wr,out,nh,ne,init,input,output,pool;
    float slots[31*1024],stats[1024*4],bias[1024],bx[3072],br[3072];
} BDSampler;

static struct {
    BDLayer layers[40];
    BDSampler sampler;
    TensorFile sampler_file;
    float offset[2048];
    void *tiles;
    int width;
} overtone;
