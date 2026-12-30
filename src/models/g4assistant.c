#include "g4assistant.h"
#include "safetensors.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Some matrices follow a single BF16 layer scalar. Repack once so
// device reads of adjacent weight pairs are always word aligned.
static int read_weight(TensorFile *f,int layer,const char *key,void *dst,int rows,int cols) {
    char name[128];
    if (layer<0) strcpy(name,key);
    else snprintf(name,sizeof(name),"model.layers.%d.%s",layer,key);
    Tensor t;
    if (tensor_get(f,name,&t) || strcmp(t.dtype,"BF16") ||
        t.rank!=(cols ? 2 : 1) || t.shape[0]!=rows || (cols && t.shape[1]!=cols)) {
        fprintf(stderr,"Unexpected Gemma assistant tensor %s\n",name);
        return 1;
    }
    if (cols) memcpy(dst,t.data,t.bytes);
    else for (int i=0;i<rows;i++) {
        unsigned short bits;
        memcpy(&bits,t.data+2*i,2);
        unsigned value=(unsigned)bits<<16;
        float *v=dst;
        memcpy(v+i,&value,4);
        if (!isfinite(v[i])) return 1;
    }
    return 0;
}

static int read_assistant(TensorFile *f,G4Assistant *a) {
    if (read_weight(f,-1,"model.embed_tokens.weight",a->head,G4_VOCAB,G4A_D) ||
        read_weight(f,-1,"model.norm.weight",a->norm,G4A_D,0) ||
        read_weight(f,-1,"pre_projection.weight",a->pre,G4A_D,2*G4_D) ||
        read_weight(f,-1,"post_projection.weight",a->post,G4_D,G4A_D)) return 1;
    for (int i=0;i<G4A_LAYERS;i++) {
        G4AssistantLayer *b=a->layers+i;
        int offset=i*G4A_Q*G4A_D,width=i==G4A_LAYERS-1 ? 512 : 256;
        if (read_weight(f,i,"input_layernorm.weight",b->input,G4A_D,0) ||
            read_weight(f,i,"post_attention_layernorm.weight",b->post,G4A_D,0) ||
            read_weight(f,i,"pre_feedforward_layernorm.weight",b->ffn,G4A_D,0) ||
            read_weight(f,i,"post_feedforward_layernorm.weight",b->out,G4A_D,0) ||
            read_weight(f,i,"layer_scalar",&b->scale,1,0) ||
            read_weight(f,i,"self_attn.q_norm.weight",b->qn,width,0) ||
            read_weight(f,i,"self_attn.q_proj.weight",a->q+offset,G4_HEADS*width,G4A_D) ||
            read_weight(f,i,"self_attn.o_proj.weight",a->o+offset,G4A_D,G4_HEADS*width) ||
            read_weight(f,i,"mlp.gate_proj.weight",b->gate,G4A_FF,G4A_D) ||
            read_weight(f,i,"mlp.up_proj.weight",b->up,G4A_FF,G4A_D) ||
            read_weight(f,i,"mlp.down_proj.weight",b->down,G4A_D,G4A_FF)) return 1;
    }
    return 0;
}

int g4_read_assistant(G4Assistant *a,const char *path) {
    TensorFile f;
    if (!a || tensor_open(&f,path,0)) return 1;
    int bad=read_assistant(&f,a);
    tensor_close(&f);
    return bad;
}

int g4_load_assistant(G4Cuda *g,const char *path) {
    if (!g) return 1;
    G4Assistant *a=calloc(1,sizeof(*a));
    int bad=g4_read_assistant(a,path) || cuda_g4_assistant(g,a);
    free(a);
    return bad;
}
