#include "stories.h"
#include "formats.h"
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern long long cf_stories_step(const float *, float *, float *, float *,
                                 long long, long long, long long);

static const float *weights;
static char vocab[512][8];
static float scores[512];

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

int stories_load(const char *path, const char *tokenizer) {
    const char *ext=strrchr(path,'.');
    if (ext && !strcmp(ext,".gguf")) {
        StoryPack *pack=calloc(1,sizeof(StoryPack));
        if (!pack || gguf(path,pack)) { free(pack); return -1; }
        memcpy(vocab,pack->vocab,sizeof(vocab));
        memcpy(scores,pack->scores,sizeof(scores));
        weights=pack->data;
        return 0;
    }
    FILE *f = fopen(tokenizer,"rb");
    if (!f) return -1;
    int bad = read_vocab(f);
    fclose(f);
    if (bad) return -1;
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

static int lookup(const char *word) {
    for (int i = 259; i < 512; i++) if (!strcmp(word,vocab[i])) return i;
    return -1;
}

static int encode(int *ids, const char *prompt) {
    int n = 1;
    ids[0] = 1;
    if (!*prompt) return n;
    if (strlen(prompt) > 3584) return -1;
    ids[n++] = lookup(" ");
    if (ids[1] < 0) return -1;
    while (*prompt) {
        char word[8];
        int len = 0;
        do {
            word[len++] = *prompt++;
        } while (len < 4 && (*prompt & 192) == 128);
        word[len] = 0;
        int id = lookup(word);
        if (id >= 0) ids[n++] = id;
        else for (int j = 0; j < len; j++) ids[n++] = (unsigned char)word[j]+3;
    }
    // Merge the highest-scoring pair, preferring the first occurrence.
    for (;;) {
        int best = -1, index = -1;
        for (int i = 1; i+1 < n; i++) {
            if (ids[i] < 259 || ids[i+1] < 259) continue;
            const char *a = vocab[ids[i]], *b = vocab[ids[i+1]];
            if (strlen(a)+strlen(b) > 7) continue;
            char pair[8];
            strcpy(pair,a);
            strcat(pair,b);
            int id = lookup(pair);
            if (id >= 0 && (best < 0 || scores[id] > scores[best])) {
                best = id;
                index = i;
            }
        }
        if (best < 0) break;
        ids[index] = best;
        n--;
        memmove(ids+index+1,ids+index+2,(n-index-1)*sizeof(int));
    }
    return n;
}

typedef struct { float score; int id; } Candidate;

static int descending(const void *left, const void *right) {
    const Candidate *a=left, *b=right;
    if (a->score==b->score) return a->id-b->id;
    return a->score>b->score ? -1 : 1;
}

static int predict(Story *s, int pos, int last) {
    int sample=last && s->sampling.temperature>0 && s->sampling.top_k!=1;
    int best=cf_stories_step(weights,s->keys,s->values,s->scratch,
                             s->tokens[pos],pos,sample ? 2 : last);
    if (!sample) return best;
    Candidate choices[512];
    double cumulative[512];
    for (int i=0; i<512; i++) {
        choices[i].score=s->scratch[600+i];
        choices[i].id=i;
    }
    qsort(choices,512,sizeof(Candidate),descending);
    int n=s->sampling.top_k;
    if (!n) n=512;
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

int stories_begin(Story *s, const char *prompt) {
    int count = encode(s->tokens,prompt);
    if (count < 1 || count > 512) return -1;
    if (s->sampling.seed<0) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC,&now);
        s->rng=(unsigned)now.tv_nsec ^ (unsigned)now.tv_sec;
    } else s->rng=(unsigned)s->sampling.seed;
    for (int pos = 0; pos < count; pos++) s->next=predict(s,pos,pos+1==count);
    s->position = count;
    return count;
}

// Produce one token. Compute its successor only when requested.
int stories_next(Story *s, char *piece) {
    int pos = s->position;
    if (pos > 512) return 0;
    int token = s->next;
    if (token < 0) {
        token=predict(s,pos-1,1);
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
