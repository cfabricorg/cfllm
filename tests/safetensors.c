// Repack the reference weights in HF Llama order to exercise the importer.
#include <stdio.h>
#include <string.h>

static FILE *out;
static long offset;
static float data[264128];
static void tensor(const char *name,int rows,int cols) {
    long next=offset+rows*cols*4;
    if (offset) fputc(',',out);
    fprintf(out,"\"%s.weight\":{\"dtype\":\"F32\",\"shape\":[",name);
    if (rows>1) fprintf(out,"%d,",rows);
    fprintf(out,"%d],\"data_offsets\":[%ld,%ld]}",cols,offset,next);
    offset=next;
}

int main(void) {
    FILE *f=fopen("build/models/stories260K.bin","rb");
    if (!f || fseek(f,28,SEEK_SET) || fread(data,4,264128,f)!=264128) return 1;
    fclose(f);
    out=fopen("build/models/stories260K.safetensors","wb");
    long size=8192;
    if (!out || fwrite(&size,8,1,out)!=1) return 1;
    fputc('{',out);
    tensor("model.embed_tokens",512,64);
    const char *names[]={"input_layernorm","self_attn.q_proj","self_attn.k_proj",
        "self_attn.v_proj","self_attn.o_proj","post_attention_layernorm",
        "mlp.gate_proj","mlp.down_proj","mlp.up_proj"};
    int rows[]={1,64,32,32,64,1,172,64,172};
    for (int i=0; i<9; i++) for (int l=0; l<5; l++) {
        char name[96];
        snprintf(name,sizeof(name),"model.layers.%d.%s",l,names[i]);
        if (i==1 || i==2) {
            for (int h=0; h<rows[i]; h+=8) {
                float copy[512];
                float *head=data+offset/4+h*64;
                memcpy(copy,head,sizeof(copy));
                for (int j=0; j<8; j++)
                    memcpy(head+64*j,copy+64*(j%4*2+j/4),256);
            }
        }
        tensor(name,rows[i],i==7 ? 172 : 64);
    }
    tensor("model.norm",1,64);
    fputc('}',out);
    if (ftell(out)>size+8) return 1;
    while (ftell(out)<size+8) if (fputc(' ',out)==EOF) return 1;
    if (fwrite(data,1,offset,out)!=offset) return 1;
    return fclose(out)!=0;
}
