#include "stories.h"
#include "../train/lora.h"
#include "../guide.h"
#include "formats.h"
#include "gguf.h"
#include "../kernels/cuda.h"
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern long long cf_stories_step(const float *, float *, float *, float *,
                                 long long, long long, long long, long long);

int story_vocab=512;
static const float *weights;
static const float *adapter;
static char vocab[512][8];
static float scores[512];
static int words[512];

static HipStory hip_story;
void stories_enable_hip(HipStory run) { hip_story=run; }

int stories_enable_cuda(void) {
    return cuda_story_start(weights,sizeof(((StoryPack *)0)->data),
                            adapter,adapter ? STORY_PARAMS*sizeof(float) : 0,cf_draft_enabled());
}

// Keep the first ID for duplicate pieces, as in the original linear search.
static int *word_slot(const char *word) {
    unsigned h=0;
    for (int i=0; word[i]; i++) h=h*31+(unsigned char)word[i];
    h&=511;
    while (words[h] && strcmp(vocab[words[h]],word)) h=(h+1)&511;
    return words+h;
}

static void index_vocab(void) {
    memset(words,0,sizeof(words));
    for (int i=259; i<512; i++) {
        int *slot=word_slot(vocab[i]);
        if (!*slot) *slot=i;
    }
}

static int read_vocab(FILE *file) {
    int longest;
    if (fread(&longest,4,1,file) != 1 || longest != 7) return -1;
    for (int i = 0; i < 512; i++) {
        int n;
        if (fread(scores+i,4,1,file) != 1 || fread(&n,4,1,file) != 1 || n < 1 || n > longest)
            return -1;
        if (fread(vocab[i],1,n,file) != n) return -1;
        vocab[i][n] = 0;
    }
    return fgetc(file) == EOF ? 0 : -1;
}

int stories_vocabulary(const char *tokenizer,char words[512][8]) {
    FILE *f=fopen(tokenizer,"rb");
    if (!f) { perror(tokenizer); return 1; }
    int bad=read_vocab(f);
    fclose(f);
    if (bad) { fprintf(stderr,"Invalid TinyStories vocabulary in %s\n",tokenizer); return 1; }
    memcpy(words,vocab,sizeof(vocab));
    return 0;
}

int stories_load(const char *path, const char *tokenizer) {
    const char *ext=strrchr(path,'.');
    if ((ext && !strcmp(ext,".gguf")) || (!*tokenizer && gguf_magic(path))) {
        StoryPack *pack=calloc(1,sizeof(StoryPack));
        if (!pack || gguf(path,pack)) { free(pack); return -1; }
        memcpy(vocab,pack->vocab,sizeof(vocab));
        memcpy(scores,pack->scores,sizeof(scores));
        index_vocab();
        weights=pack->data;
        return 0;
    }
    FILE *f = fopen(tokenizer,"rb");
    if (!f) return -1;
    int bad = read_vocab(f);
    fclose(f);
    if (bad) return -1;
    index_vocab();
    if (ext && !strcmp(ext,".safetensors")) {
        StoryPack *pack=calloc(1,sizeof(StoryPack));
        if (!pack || safetensors(path,pack)) { free(pack); return -1; }
        weights=pack->data;
        return 0;
    }
    f = fopen(path,"rb");
    if (!f) return -1;
    int expected[] = {64,172,5,8,4,512,512};
    int header[7];
    if (fread(header,4,7,f) != 7 || memcmp(header,expected,28) ||
        fseek(f,0,SEEK_END) || ftell(f) != 1056540) {
        fclose(f);
        return -1;
    }
    const float *mapped = mmap(NULL,1056540,PROT_READ,MAP_PRIVATE,fileno(f),0);
    fclose(f);
    if (mapped == MAP_FAILED) return -1;
    weights = mapped + 7;
    return 0;
}

static int merged(int left, int right) {
    if (left<259 || right<259) return 0;
    const char *a=vocab[left], *b=vocab[right];
    if (strlen(a)+strlen(b)>7) return 0;
    char pair[8];
    strcpy(pair,a);
    strcat(pair,b);
    return *word_slot(pair);
}

static int encode(int *ids, const char *prompt, int initial) {
    int n = 1;
    ids[0] = 1;
    if (!*prompt) return n;
    if (strlen(prompt) > 3584) return -1;
    if (initial) {
        ids[n++] = *word_slot(" ");
        if (!ids[1]) return -1;
    }
    while (*prompt) {
        char word[8];
        int len = 0;
        do {
            word[len++] = *prompt++;
        } while (len < 4 && (*prompt & 192) == 128);
        word[len] = 0;
        int id = *word_slot(word);
        if (id) ids[n++] = id;
        else for (int j = 0; j < len; j++) ids[n++] = (unsigned char)word[j]+3;
    }
    // Only the two neighbors of a merge need fresh vocabulary lookups.
    // Scan left to right to preserve the first occurrence on equal scores.
    int pairs[3586];
    for (int i=1; i+1<n; i++) pairs[i]=merged(ids[i],ids[i+1]);
    for (;;) {
        int best = -1, index = -1;
        for (int i = 1; i+1 < n; i++) {
            int id = pairs[i];
            if (id && (best < 0 || scores[id] > scores[best])) {
                best = id;
                index = i;
            }
        }
        if (best < 0) break;
        ids[index] = best;
        n--;
        memmove(ids+index+1,ids+index+2,(n-index-1)*sizeof(int));
        if (index>1) pairs[index-1]=merged(ids[index-1],best);
        if (index+1<n) {
            pairs[index]=merged(best,ids[index+1]);
            memmove(pairs+index+1,pairs+index+2,(n-index-2)*sizeof(int));
        }
    }
    return n;
}

// Keep the serving prompt intact. Only the initial span gets a dummy space.
int stories_pair(Story *s,const char *user,const char *answer,int *first) {
    int ids[3586];
    s->position=0;
    int start=encode(s->tokens,user,1);
    int n=encode(ids,answer,0);
    if (start<1 || n<2 || start+n-1>512) return -1;
    memcpy(s->tokens+start,ids+1,(n-1)*sizeof(int));
    s->tokens[start+n-1]=2;
    *first=start;
    return start+n;
}

void stories_teacher(Story *s,int pos,int score) {
    s->position=0;
    cf_stories_step(weights,s->keys,s->values,s->scratch,s->tokens[pos],pos,score ? 2 : 0,512);
}

// Local cache identity over the decoded checkpoint and tokenizer.
unsigned long long stories_identity(void) {
    const void *parts[]={weights,vocab,scores};
    size_t sizes[]={sizeof(((StoryPack *)0)->data),sizeof(vocab),sizeof(scores)};
    unsigned long long h=14695981039346656037ULL;
    for (int i=0;i<3;i++) {
        const unsigned char *p=parts[i];
        for (size_t j=0;j<sizes[i];j++) h=(h^p[j])*1099511628211ULL;
    }
    return h;
}

void stories_adapter(const float *factors) {
    adapter=factors;
}

typedef struct { float score; int id; } Candidate;

static int descending(const void *left, const void *right) {
    const Candidate *a=left, *b=right;
    if (a->score==b->score) return a->id-b->id;
    return a->score>b->score ? -1 : 1;
}

static const char *guided_piece(void *ctx,int id,size_t *length) {
    if (id<4 || (id<259 && id>=131)) return NULL;
    if (id<259) {
        *length=1;
        return (const char *)ctx+id-3;
    }
    *length=strlen(vocab[id]);
    return vocab[id];
}

static int sample_token(Story *s, const float *logits) {
    if (s->sampling.guide || output_allowed) {
        char bytes[128];
        for (int i=0;i<128;i++) bytes[i]=i;
        return sample_row(&s->sampling,&s->rng,logits,story_vocab,guided_piece,bytes);
    }
    int n=s->sampling.top_k;
    if (!n || n>story_vocab) n=story_vocab;
    Candidate choices[512];
    double cumulative[512];
    if (n<=64) {
        // Keep only the best K. Insert after equal scores (IDs arrive in order).
        int used=0;
        for (int i=0; i<story_vocab; i++) {
            float score=logits[i];
            if (used==n && score<=choices[n-1].score) continue;
            int lo=0, hi=used<n ? used : n-1;
            while (lo<hi) {
                int mid=(lo+hi)/2;
                if (score>choices[mid].score) hi=mid;
                else lo=mid+1;
            }
            if (used<n) used++;
            memmove(choices+lo+1,choices+lo,(used-lo-1)*sizeof(Candidate));
            choices[lo].score=score;
            choices[lo].id=i;
        }
    } else {
        for (int i=0; i<story_vocab; i++) {
            choices[i].score=logits[i];
            choices[i].id=i;
        }
        qsort(choices,story_vocab,sizeof(Candidate),descending);
    }
    double mass=0;
    for (int i=0; i<n; i++) {
        mass+=exp((choices[i].score-choices[0].score)/s->sampling.temperature);
        cumulative[i]=mass;
    }
    double cutoff=mass*s->sampling.top_p;
    while (n>1 && cumulative[n-2]>=cutoff) n--;
    // Per-sequence generator, including seed zero. Never share state between workers.
    s->rng=s->rng*1664525u+1013904223u;
    double draw=(double)s->rng*(1.0/4294967296.0)*cumulative[n-1];
    for (int i=0; i<n; i++) if (draw<cumulative[i]) return choices[i].id;
    return choices[n-1].id;
}

// The GPU consumes positions [start,end), producing IDs [prompt,end].
// A negative pending position denotes two candidates for the same
// output queue. The mapped arguments live until the stream drains.
static int submit(Story *s, int start, int prompt, int sample, int prefill) {
    CfLookup *d=&s->lookup;
    if (!prefill && d->width && prompt<s->last &&
        cf_lookup_plan(d,s->tokens,prompt,2,story_vocab,1,2)==2 && d->ids[1]>=3) {
        memcpy(s->cuda->tokens+start,d->ids,2*sizeof(int));
        if (cuda_story_launch(s->cuda,start,prompt,prompt+1,sample,story_vocab,1)) return 1;
        s->pending=-1;
        return 0;
    }
    // Send the first streaming token as soon as prefill completes.
    int end=sample || (prefill && s->stream) ? prompt : prompt+7;
    if (end>s->last) end=s->last;
    if (prefill || sample)
        memcpy(s->cuda->tokens+start,s->tokens+start,(prompt-start)*sizeof(int));
    if (cuda_story_launch(s->cuda,start,prompt,end,sample,story_vocab,0)) return 1;
    s->pending=end;
    return 0;
}

static int predict(Story *s, int start, int prompt) {
    int sample=output_allowed || s->sampling.guide || (s->sampling.temperature>0 && s->sampling.top_k!=1);
    if (hip_story) {
        if (prompt<=s->ready) return s->tokens[prompt];
        int end=sample || s->stream ? prompt : prompt+7;
        if (end>s->last) end=s->last;
        if (hip_story(weights,s->tokens,s->scratch+600,start,prompt,end,sample,story_vocab,
                      adapter,adapter ? STORY_PARAMS*sizeof(float) : 0)) return -1;
        s->ready=end;
        return sample ? sample_token(s,s->scratch+600) : s->tokens[prompt];
    }
    if (!s->cuda) {
        for (int i=start; i<prompt-1; i++)
            cf_stories_step(weights,s->keys,s->values,s->scratch,s->tokens[i],i,0,story_vocab);
        int best=cf_stories_step(weights,s->keys,s->values,s->scratch,
                                 s->tokens[prompt-1],prompt-1,sample || adapter ? 2 : 1,story_vocab);
        if (adapter) {
            float z[STORY_RANK], *logits=s->scratch+600;
            cf_lora_add(s->scratch+64,adapter,z,logits,story_vocab,64,STORY_RANK);
            if (!sample) {
                best=0;
                for (int i=1;i<story_vocab;i++) if (logits[i]>logits[best]) best=i;
            }
        }
        return sample ? sample_token(s,s->scratch+600) : best;
    }
    if (prompt<=s->ready) return s->tokens[prompt];
    if (!s->pending && submit(s,start,prompt,sample,!s->position)) return -1;
    if (cuda_story_wait()) return -1;
    int end=s->pending;
    s->pending=0;
    if (end<0) {
        // Both candidate positions have causal KV. Only sample a bonus
        // after a match. The next launch overwrites any rejected slot.
        CfLookup *d=&s->lookup;
        d->ready[0]=sample ? sample_token(s,s->cuda->logits) : s->cuda->tokens[prompt];
        if (d->ready[0]==d->ids[1])
            d->ready[1]=sample ? sample_token(s,s->cuda->logits+512) : s->cuda->tokens[prompt+1];
        int used=cf_lookup_commit(d,2,1,2);
        if (d->trace) fprintf(stderr,"TinyStories lookup position=%d proposed=1 matched=%d\n",start,used-1);
        for (int i=0;i<used;i++) s->tokens[prompt+i]=cf_lookup_take(d);
        s->ready=prompt+used-1;
        if (sample) return s->tokens[prompt];
    } else {
        s->ready=end;
        if (sample) return sample_token(s,s->cuda->logits);
    }

    // Overlap decoding the next chunk with CPU detokenization and I/O.
    // An early stop leaves the remainder of this chunk uninitialized.
    for (int i=prompt; i<=s->ready; i++) {
        if (end>=0) s->tokens[i]=s->cuda->tokens[i];
        if (s->tokens[i]<3 || s->tokens[i]>=512) return s->tokens[prompt];
    }
    if (s->ready<s->last && submit(s,s->ready,s->ready+1,0,0)) return -1;
    return s->tokens[prompt];
}

int stories_begin(Story *s, const char *prompt) {
    // A disconnected streaming client may have left a launch in flight.
    if (s->pending && cuda_story_wait()) return -2;
    s->pending=s->ready=0;
    int ids[3586];
    int count=encode(ids,prompt,1);
    if (count<1 || count>512) return -1;
    // The last delivered token may not have been evaluated. Never reuse
    // pending predictions. Rescore the final input under the new sampler.
    int keep=0;
    while (keep<count-1 && keep<s->position-1 && s->tokens[keep]==ids[keep]) keep++;
    memcpy(s->tokens+keep,ids+keep,(count-keep)*sizeof(int));
    s->cached=keep;
    s->position=0;
    if (s->sampling.seed<0) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC,&now);
        s->rng=(unsigned)now.tv_nsec ^ (unsigned)now.tv_sec;
    } else s->rng=(unsigned)s->sampling.seed;
    // Ask for two guesses to screen out weak one-token suffix matches.
    if (s->cuda) cf_lookup_init_scored(&s->lookup,&s->sampling,s->cuda->paired ? 3 : 0);
    s->last=512;
    if (s->limit>0 && s->limit<513-count) s->last=count+s->limit-1;
    s->next=predict(s,keep,count);
    if (s->next<0) return -2;
    s->position = count;
    return count;
}

int stories_next(Story *s, char *piece) {
    int pos = s->position;
    if (pos > s->last) return 0;
    int token = s->next;
    if (token < 0) {
        token=predict(s,pos-1,pos);
        if (token<0) return -1;
    }
    if (token < 3 || token >= 512) return 0;
    if (token < 259) {
        piece[0] = token-3;
        piece[1] = 0;
    } else {
        const char *word = vocab[token];
        if (pos == 1 && *word == ' ') word++;
        strcpy(piece,word);
    }
    s->tokens[pos] = token;
    s->position = pos+1;
    s->next = -1;
    return token;
}
