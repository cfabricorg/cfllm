// Gemma 4 uses raw UTF-8 symbols and explicitly ranked BPE pairs. Only
// the template inserts control IDs, even when user text spells a marker.
#include "gemma4.h"
#include <stdlib.h>
#include <string.h>

enum { WORDS=524288, PAIRS=1048576, MAX_BYTES=8192, BYTE0=238 };
typedef struct { int a,b,id,rank; } Pair;
struct G4Tokenizer {
    char word[G4_VOCAB][G4_PIECE];
    int index[WORDS];
    Pair pairs[PAIRS];
};

static unsigned slot(const G4Tokenizer *t,const char *s) {
    unsigned h=0;
    for (int i=0;s[i];i++) h=h*31+(unsigned char)s[i];
    h&=WORDS-1;
    while (t->index[h] && strcmp(t->word[t->index[h]-1],s)) h=(h+1)&(WORDS-1);
    return h;
}

static int id(const G4Tokenizer *t,const char *s) {
    return t->index[slot(t,s)]-1;
}

static unsigned pair(const G4Tokenizer *t,int a,int b) {
    unsigned h=((unsigned)a*2654435761u+(unsigned)b*7919u)&(PAIRS-1);
    while (t->pairs[h].rank && (t->pairs[h].a!=a || t->pairs[h].b!=b))
        h=(h+1)&(PAIRS-1);
    return h;
}

void g4_tokenizer_free(G4Tokenizer *t) { free(t); }

G4Tokenizer *g4_tokenizer(FILE *f,const GgufInfo *info) {
    if (info->vocab!=G4_VOCAB || info->pairs<1 || info->pairs>PAIRS/2 ||
        info->tokens<=0 || info->merges<=0 || fseek(f,info->tokens,SEEK_SET)) return NULL;
    G4Tokenizer *t=calloc(1,sizeof(*t));
    if (!t) return NULL;
    for (int i=0;i<G4_VOCAB;i++) {
        char *s=t->word[i];
        if (gguf_string(f,s,sizeof(t->word[i])) || !*s) goto bad;
        unsigned h=slot(t,s);
        if (t->index[h]) goto bad;
        t->index[h]=i+1;
    }
    if (id(t,"<bos>")!=2 || id(t,"<eos>")!=1 || id(t,"<|turn>")!=105 ||
        id(t,"<turn|>")!=106 || id(t,"<|channel>")!=100 || id(t,"<channel|>")!=101 ||
        id(t,"<|tool>")!=G4_TOOL || id(t,"<tool|>")!=G4_END_TOOL ||
        id(t,"<|tool_call>")!=G4_CALL || id(t,"<tool_call|>")!=G4_END_CALL ||
        id(t,"<|tool_response>")!=G4_RESPONSE || id(t,"<tool_response|>")!=G4_END_RESPONSE ||
        id(t,"<|\"|>")!=G4_QUOTE || id(t,"\n")!=107 || id(t,"user")!=2364 ||
        id(t,"model")!=4368 || id(t,"thought")!=45518) goto bad;
    for (int i=0;i<256;i++) {
        char key[16];
        snprintf(key,sizeof(key),"<0x%02X>",i);
        if (id(t,key)!=BYTE0+i) goto bad;
    }
    if (fseek(f,info->merges,SEEK_SET)) goto bad;
    for (int i=1;i<=info->pairs;i++) {
        char s[192];
        if (gguf_string(f,s,sizeof(s))) goto bad;
        char *sep=strchr(s,' ');
        if (!sep) goto bad;
        *sep=0;
        int a=id(t,s),b=id(t,sep+1);
        memmove(sep,sep+1,strlen(sep+1)+1);
        int merged=id(t,s);
        if (a<0 || b<0 || merged<0) goto bad;
        Pair *p=t->pairs+pair(t,a,b);
        if (p->rank) goto bad;
        p->a=a; p->b=b; p->rank=i; p->id=merged;
    }
    return t;
bad:
    free(t);
    return NULL;
}

static int symbols(const G4Tokenizer *t,const unsigned char *s,int len,int *out) {
    int count=0;
    for (int i=0;i<len;) {
        unsigned c=s[i];
        int n=c<128 ? 1 : c<194 ? 0 : c<224 ? 2 : c<240 ? 3 : c<=244 ? 4 : 0;
        if (!n || n>len-i) return -1;
        for (int j=1;j<n;j++) if ((s[i+j]&192)!=128) return -1;
        char key[5]={0};
        memcpy(key,s+i,n);
        int token=id(t,c==' ' ? "▁" : key);
        if (token>=107) out[count++]=token;
        else for (int j=0;j<n;j++) out[count++]=BYTE0+s[i+j];
        i+=n;
    }
    return count;
}

int g4_text(const G4Tokenizer *t,const char *user,size_t len,int *ids,int cap) {
    if (!len || len>MAX_BYTES || memchr(user,0,len)) return -1;
    int tokens[MAX_BYTES];
    int n=symbols(t,(const unsigned char *)user,len,tokens);
    if (n<1) return -1;
    // The short-context reference keeps a bounded array of live pairs.
    // Recompute only the two neighbors after each leftmost minimum.
    const Pair *live[MAX_BYTES];
    for (int i=0;i<n-1;i++) live[i]=t->pairs+pair(t,tokens[i],tokens[i+1]);
    while (n>1) {
        int best=-1;
        for (int i=0;i<n-1;i++) {
            if (live[i]->rank && live[i]->id>=107 &&
                (best<0 || live[i]->rank<live[best]->rank)) best=i;
        }
        if (best<0) break;
        tokens[best]=live[best]->id;
        n--;
        memmove(tokens+best+1,tokens+best+2,(n-best-1)*sizeof(int));
        if (best) live[best-1]=t->pairs+pair(t,tokens[best-1],tokens[best]);
        if (best+1<n) {
            live[best]=t->pairs+pair(t,tokens[best],tokens[best+1]);
            memmove(live+best+1,live+best+2,(n-best-2)*sizeof(*live));
        }
    }
    if (n>cap) return -1;
    memcpy(ids,tokens,n*sizeof(int));
    return n;
}

int g4_prompt(const G4Tokenizer *t,const char *user,int *ids) {
    // <bos><|turn>user\n...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>
    const int prefix[]={2,105,2364,107};
    const int suffix[]={106,107,105,4368,107,100,45518,107,101};
    const char *spaces=" \t\r\n";
    user+=strspn(user,spaces);
    size_t len=strlen(user);
    while (len && strchr(spaces,user[len-1])) len--;
    if (!len || len>MAX_BYTES) return -1;
    int n=g4_text(t,user,len,ids+4,G4_CONTEXT-13);
    if (n<1) return -1;
    memcpy(ids,prefix,sizeof(prefix));
    memcpy(ids+4+n,suffix,sizeof(suffix));
    return n+13;
}

int g4_piece(const G4Tokenizer *t,int token,char *out) {
    if (token<0 || token>=G4_VOCAB) return -1;
    if (token>=BYTE0 && token<BYTE0+256) {
        out[0]=token-BYTE0;
        out[1]=0;
        return 1;
    }
    const char *p=t->word[token];
    int n=0;
    while (*p) {
        if (!strncmp(p,"▁",3)) {
            out[n++]=' ';
            p+=3;
        } else out[n++]=*p++;
    }
    out[n]=0;
    return n;
}

int g4_write(const G4Tokenizer *t,int token,FILE *out) {
    char piece[G4_PIECE];
    int n=g4_piece(t,token,piece);
    return n<0 || fwrite(piece,1,n,out)!=n;
}
