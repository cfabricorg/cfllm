// Structured pruning of a checked Gemma GGUF. The hidden dimension,
// attention, embeddings, tokenizer and all vocabulary IDs stay intact.
#include "g4profile.h"
#include "../cli.h"
#include "sha256.h"
#include "../train/g4fit.h"
#include "qwen4.h"
#include "../kernels/ggml.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
extern FILE *fmemopen(void *,size_t,const char *);

typedef struct { int index; double energy; } Rank;

static int higher(const void *a,const void *b) {
    const Rank *x=a,*y=b;
    if (x->energy!=y->energy) return x->energy>y->energy ? -1 : 1;
    return x->index-y->index;
}

static int select_rows(const float *energy,int *indices,int width,int keep,int group) {
    Rank rank[G4_FF];
    unsigned char live[G4_FF]={0};
    for (int i=0;i<width/group;i++) {
        rank[i].index=i;
        rank[i].energy=0;
        for (int j=0;j<group;j++) rank[i].energy+=energy[i*group+j];
    }
    qsort(rank,width/group,sizeof(Rank),higher);
    if (rank[0].energy<=0) return 1;
    for (int i=0;i<keep/group;i++) live[rank[i].index]=1;
    // Keep parent order, including all 256 values in a selected block.
    int n=0;
    for (int i=0;i<width;i++) if (live[i/group]) indices[n++]=i;
    return n!=keep;
}

static int by_count(const void *a,const void *b) {
    unsigned long x=*(const unsigned long *)a,y=*(const unsigned long *)b;
    return x>y ? -1 : x<y;
}

// Inspect a frozen snapshot without loading the original weights. Emit only aggregates.
int g4_activity(int argc,char **argv) {
    double fraction=0;
    const char *path=NULL;
    for (int i=3;i<argc;i+=2) {
        if (i+1==argc) return cli_usage("inspect");
        if (!fraction && !strcmp(argv[i],"--keep")) {
            char *end;
            fraction=strtod(argv[i+1],&end);
            if (*end || !(fraction>0 && fraction<=1)) return cli_usage("inspect");
        } else if (!path && !strcmp(argv[i],"--replay")) path=argv[i+1];
        else return cli_usage("inspect");
    }
    G4Profile *p=g4_profile_read(NULL,argv[2],0);
    if (!p) return 1;
    int bad=1,examples=0,unique=0;
    if (path) {
        G4Replay replay;
        int split[G4_EXAMPLES];
        if (g4_replay_load(&replay,p->sample,path,0)) {
            fprintf(stderr,"Invalid Gemma replay or mismatched parent\n");
            goto done;
        }
        examples=replay.count;
        unique=g4_fit_prompts(&replay,split);
    }
    double blocks=p->width*(fraction ? fraction : .75)/256;
    int units=(int)blocks;
    if (blocks-units>.5 || (blocks-units==.5 && units%2)) units++;
    int keep=units*256;
    if (keep<256) keep=256;
    double mean[2]={0},worst[2]={1,1};
    int indices[G4_FF];
    for (int l=0;l<G4_LAYERS;l++) {
        const float *energy=p->energy[l];
        double total=0;
        for (unsigned i=0;i<p->width;i++) total+=energy[i];
        if (total<=0) { fprintf(stderr,"Empty activity in layer %d\n",l); goto done; }
        for (int b=0;b<2;b++) {
            if (select_rows(energy,indices,p->width,keep,b ? 256 : 1)) goto done;
            double sum=0;
            for (int i=0;i<keep;i++) sum+=energy[indices[i]];
            mean[b]+=sum/total/G4_LAYERS;
            if (sum/total<worst[b]) worst[b]=sum/total;
        }
    }
    qsort(p->tokens,G4_VOCAB,sizeof(*p->tokens),by_count);
    long top=0;
    int ids=0;
    for (int i=0;i<1024;i++) top+=p->tokens[i];
    while (ids<G4_VOCAB && p->tokens[ids]) ids++;
    char sample[65];
    cfpkg_sha256_hex(p->sample,sample);
    printf("{\"parent_sample\":\"%s\",\"bytes\":%ld,\"rows\":%ld,\"width\":%u,\"keep\":%d,"
           "\"unique_ids\":%d,\"top1024\":%.9g,\"channels\":{\"mean\":%.9g,\"worst\":%.9g},"
           "\"blocks\":{\"mean\":%.9g,\"worst\":%.9g},\"examples\":%d,\"unique_prompts\":%d}\n",
           sample,p->bytes,p->rows,p->width,keep,ids,(double)top/p->rows,
           mean[0],worst[0],mean[1],worst[1],examples,unique);
    bad=0;
done:
    g4_profile_free(p);
    return bad;
}

typedef struct {
    const G4Matrix *w;
    const int *indices;
    int width,block,bad[16];
    unsigned char *dst;
} Down;

static void gather(void *arg,int lane,int lanes) {
    Down *d=arg;
    const G4Matrix *w=d->w;
    int bytes=gg_row_bytes(w->type,256);
    float row[G4_FF],part[256];
    for (int i=w->rows*lane/lanes;i<w->rows*(lane+1)/lanes;i++) {
        const unsigned char *src=w->data+(long)i*w->stride;
        unsigned char *dst=d->dst+(long)i*(d->width/256)*bytes;
        if (!d->block && gg_unpack(src,w->type,row,w->cols)) { d->bad[lane]=1; return; }
        for (int j=0;j<d->width;j+=256,dst+=bytes) {
            if (d->block) memcpy(dst,src+d->indices[j]/256*bytes,bytes);
            else {
                for (int k=0;k<256;k++) part[k]=row[d->indices[j+k]];
                if (gg_pack_k(part,w->type,dst)) { d->bad[lane]=1; return; }
            }
        }
    }
}

static int dimension(FILE *f,const char *name,unsigned kind,void *arg) {
    if (!strcmp(name,"gemma4.feed_forward_length")) *(long *)arg=ftell(f);
    return 0;
}

typedef struct { GgufTensor t; long end; } Record;

// g4_open has validated every source extent and matched all three shapes.
// Use its actual pointers to select the matching rows and columns.
static int export_model(FILE *out,const G4Model *m,const G4Profile *p,int width,int block) {
    FILE *f=fmemopen(m->mapping,m->size,"rb");
    if (!f) return 1;
    long pos=0;
    GgufInfo info;
    int bad=gguf_header(f,&info,dimension,&pos) || pos<=0;
    Record *rec=bad ? NULL : calloc(info.tensors,sizeof(Record));
    if (!rec) bad=1;
    for (long i=0;!bad && i<info.tensors;i++) {
        bad=gguf_tensor(f,info.alignment,&rec[i].t);
        rec[i].end=ftell(f);
    }
    long base=ftell(f);
    fclose(f);
    if (bad || base<0) { free(rec); return 1; }
    base+=(-base)&(info.alignment-1);
    const unsigned char *data=(const unsigned char *)m->mapping+base;
    int *picks=malloc(G4_LAYERS*width*sizeof(int));
    unsigned char *scratch=malloc(G4_D*gg_row_bytes(GG_Q6_K,width));
    bad=!picks || !scratch || fwrite(m->mapping,1,base,out)!=base ||
        fseek(out,pos,SEEK_SET) || fwrite(&width,4,1,out)!=1;
    for (int l=0;!bad && l<G4_LAYERS;l++)
        bad=select_rows(p->energy[l],picks+l*width,p->width,width,block ? 256 : 1);
    long offset=0;
    int changed=0;
    for (long i=0;!bad && i<info.tensors;i++) {
        GgufTensor *t=&rec[i].t;
        const unsigned char *src=data+t->offset;
        const G4Matrix *w=NULL;
        int layer=0,down=0;
        for (int l=0;l<G4_LAYERS;l++) {
            const G4Layer *b=m->layers+l;
            if (src==b->gate.data) w=&b->gate;
            if (src==b->up.data) w=&b->up;
            if (src==b->down.data) { w=&b->down; down=1; }
            if (w) { layer=l; break; }
        }
        if (w) {
            t->dim[down ? 0 : 1]=width;
            if (fseek(out,rec[i].end-28,SEEK_SET) || fwrite(t->dim,8,2,out)!=2) { bad=1; break; }
            changed++;
        }
        long bytes=gguf_bytes(t);
        if (bytes<=0 || fseek(out,rec[i].end-8,SEEK_SET) || fwrite(&offset,8,1,out)!=1 ||
            fseek(out,base+offset,SEEK_SET)) { bad=1; break; }
        const int *indices=picks+layer*width;
        if (!w) bad=fwrite(src,1,bytes,out)!=bytes;
        else if (!down) {
            for (int j=0;!bad && j<width;j++)
                bad=fwrite(src+(long)indices[j]*w->stride,w->stride,1,out)!=1;
        } else {
            Down job={w,indices,width,block,{0},scratch};
            q_parallel(gather,&job);
            for (int j=0;j<16;j++) if (job.bad[j]) bad=1;
            if (!bad) bad=fwrite(scratch,1,bytes,out)!=bytes;
        }
        offset+=bytes;
        offset+=(-offset)&(info.alignment-1);
    }
    free(rec);
    free(scratch);
    free(picks);
    return bad || changed!=3*G4_LAYERS;
}

int g4_compact(const char *path,const char *profile,const char *dest,int width,int block,const char *replay) {
    G4Model m;
    if (g4_open(&m,path)) return 1;
    G4Profile *p=g4_profile_read(&m,profile,0);
    int bad=1,validation[G4_EXAMPLES];
    G4Replay *data=replay ? malloc(sizeof(*data)) : NULL;
    if (!p || width<=0 || width%256 || width>=p->width || m.staged) {
        fprintf(stderr,"Expected a matching activity profile, a smaller width and Q4_K/Q6_K matrices\n");
    } else if (replay && (!data || g4_replay_read(data,&m,replay) || g4_fit_split(data,validation))) {
        fprintf(stderr,"Distillation needs a matching Gemma replay with at least two distinct prompts\n");
    } else {
        FILE *out=fopen(dest,"wbx");
        if (!out) perror(dest);
        else {
            q_threads(8);
            bad=export_model(out,&m,p,width,block);
            if (fflush(out)) bad=1;
            G4Model result;
            if (!bad && !(bad=g4_open(&result,dest))) {
                fprintf(stderr,"Gemma FFN %u -> %d (%s), %ld -> %ld bytes\n",
                        p->width,width,block ? "blocks" : "channels",m.size,result.size);
                if (data) bad=g4_distill(out,&m,&result,data);
                g4_close(&result);
            }
            if (fclose(out)) bad=1;
            if (bad) { fprintf(stderr,"Failed to build Gemma subset\n"); unlink(dest); }
        }
    }
    free(data);
    g4_profile_free(p);
    g4_close(&m);
    return bad;
}
