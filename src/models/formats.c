#include "formats.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// Pack the tiny FP32 decoder once. Large architectures must keep mapped views.
typedef struct {
    const char *gg, *hf;
    int rows, cols;
} Field;

static const Field fields[] = {
    {"attn_norm","input_layernorm",1,64},
    {"attn_q","self_attn.q_proj",64,64},
    {"attn_k","self_attn.k_proj",32,64},
    {"attn_v","self_attn.v_proj",32,64},
    {"attn_output","self_attn.o_proj",64,64},
    {"ffn_norm","post_attention_layernorm",1,64},
    {"ffn_gate","mlp.gate_proj",172,64},
    {"ffn_down","mlp.down_proj",64,172},
    {"ffn_up","mlp.up_proj",172,64}
};

int story_tensor(StoryPack *p, const char *name, const void *data, long rows, long cols, int hf) {
    if (!strcmp(name,hf ? "lm_head.weight" : "output.weight")) {
        if (rows!=512 || cols!=64 || p->output) return 1;
        p->output=1;
        p->head=data;
        return 0;
    }
    if (!strcmp(name,hf ? "model.embed_tokens.weight" : "token_embd.weight")) {
        if (rows!=512 || cols!=64 || p->seen[0]) return 1;
        memcpy(p->data,data,512*64*4);
        p->seen[0]=1;
        return 0;
    }
    int offset=512*64;
    for (int i=0; i<9; i++) {
        const Field *f=fields+i;
        int n=f->rows*f->cols;
        for (int l=0; l<5; l++) {
            char key[96];
            snprintf(key,sizeof(key),hf ? "model.layers.%d.%s.weight" : "blk.%d.%s.weight",
                     l,hf ? f->hf : f->gg);
            if (!strcmp(key,name)) {
                int index=1+i*5+l;
                if (rows!=f->rows || cols!=f->cols || p->seen[index]) return 1;
                p->seen[index]=1;
                float *out=p->data+offset;
                // HF Llama rotates split halves. Chapel rotates adjacent pairs.
                if (hf && (i==1 || i==2)) {
                    for (int j=0; j<rows; j++) {
                        int src=j/8*8+j%2*4+j%8/2;
                        memcpy(out+j*64,(const char *)data+src*256,256);
                    }
                } else memcpy(out,data,n*4);
                return 0;
            }
            offset+=n;
        }
    }
    if (strcmp(name,hf ? "model.norm.weight" : "output_norm.weight") ||
        rows!=1 || cols!=64 || p->seen[46]) return 1;
    p->seen[46]=1;
    memcpy(p->data+offset,data,256);
    return 0;
}

int story_finish(StoryPack *p) {
    for (int i=0; i<47; i++) if (!p->seen[i]) return 1;
    if (p->output && memcmp(p->head,p->data,512*64*4)) return 1;
    float *rope=p->data+260032;
    for (int i=0; i<2048; i++) {
        double angle=(i/4)/pow(10.0,i%4);
        rope[i]=cos(angle);
        rope[2048+i]=sin(angle);
    }
    return 0;
}
