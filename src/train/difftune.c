// Supervised output LoRA. Freeze the prompt, corrupt only reply tokens
// and train on same-position targets, including the Qwen end of turn.
#include "../models/diffusion.h"
#include "chat.h"
#include "lora.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    Diffusion *d;
    FlashHead *head;
    float *grad;
    unsigned rng;
    long tokens,correct;
    double loss;
} Fit;

static int turn(void *arg,TrainChat *row,int turn) {
    Fit *f=arg;
    Diffusion *d=f->d;
    FlashHead *h=f->head;
    if (row->tools || row->calls || row->results || (d->tiny && turn!=1)) return 1;
    int prefix=0;
    for (int i=0;i<turn;i++) {
        TrainMessage *item=row->items+i;
        const char *role=item->role==TrainUser ? "user" : item->role==TrainSystem ? "system" : "assistant";
        if (!item->content) return 1;
        prefix=diff_turn(d,role,item->content,prefix);
    }
    prefix=diff_turn(d,"assistant",NULL,prefix);
    if (prefix<0 || !row->items[turn].content) return 1;
    int targets[DIFF_CONTEXT];
    int length=diff_encode(d,row->items[turn].content,targets,d->context-prefix-!d->tiny);
    if (length<1) return 1;
    if (!d->tiny) targets[length++]=151645;
    h->data=head_hash(h->data,d->ids,4*prefix);
    h->data=head_hash(h->data,targets,4*length);
    int block=d->options.block;
    if (d->blocked) for (int i=0;i<prefix;i+=block) {
        int n=prefix-i<block ? prefix-i : block;
        if (diff_score(d,i,n,0,0,0)) return 1;
    }
    for (int i=0;i<length;) {
        int start=prefix+i,span=length-i;
        if (d->blocked && span>block-start%block) span=block-start%block;
        int pos=d->blocked ? start : 0,n=start+span-pos;
        int labels[DIFF_TILE],count=0;
        float time=f->grad ? .05f+.95f*diff_uniform(&f->rng) : 1;
        for (int j=0;j<span;j++) {
            int id=targets[i+j];
            if (diff_uniform(&f->rng)<time || (!count && j==span-1)) {
                d->positions[count]=start+j-pos;
                labels[count++]=id;
                id=d->mask;
            }
            d->ids[start+j]=id;
        }
        if (diff_score(d,pos,n,count,time,0)) return 1;
        for (int j=0;j<count;j+=HEAD_BATCH) {
            int size=(h->cols+h->rows)*HEAD_RANK;
            HeadBatch b={.rows=h->rows,.cols=h->cols,.n=count-j<HEAD_BATCH ? count-j : HEAD_BATCH,
                .labels=labels+j,.hidden=d->hidden+j*h->cols,.scores=d->logits+j*h->rows,
                .grad=f->grad,.weights=h->values,.m=h->values+size,.v=h->values+size*2};
            if (head_batch(&b,f->grad ? ++h->steps : 0,1)) return 1;
            for (int k=0;k<b.n;k++) {
                f->loss+=b.loss[k]; f->correct+=b.match[k]; f->tokens++;
            }
        }
        memcpy(d->ids+start,targets+i,4*span);
        i+=span;
        if (i<length && diff_score(d,start-start%block,block,0,0,0)) return 1;
    }
    return 0;
}

int diff_tune(Diffusion *d,const char *data,const char *output,int epochs) {
    FlashHead *h=d->adapter ? d->adapter : fhead_create(&d->model);
    if (!h) return 1;
    d->adapter=NULL; // head_batch applies it exactly once.
    Fit f={.d=d,.head=h,.rng=42};
    if (output) f.grad=calloc((h->rows+h->cols)*HEAD_RANK,sizeof(float));
    int bad=output && !f.grad;
    for (int e=1;e<=epochs && !bad;e++) {
        f.loss=0; f.tokens=f.correct=0;
        h->data=HEAD_SEED;
        bad=train_examples(data,turn,&f) || !f.tokens;
        if (!bad) fprintf(stderr,"epoch=%d masked=%ld correct=%ld loss=%.6f\n",e,f.tokens,f.correct,f.loss/f.tokens);
    }
    // A masked epoch can have a variable number of microbatches. Publish
    // this fit as a single optimizer run in the shared adapter format.
    h->epochs=1;
    if (!bad && output) bad=fhead_write(output,h);
    free(f.grad);
    free(h);
    return bad;
}
