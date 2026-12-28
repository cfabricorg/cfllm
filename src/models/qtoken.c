// Shared byte-level BPE. Each profile supplies vocabulary IDs and a splitter.
#include "qtoken.h"
#include "qwen4.h"
#include "safetensors.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int a,b,id; } Pair;
static Pair *pairs;
static char **pieces;
static int byte_ids[256], end_text, num_tokens, controls[Q_CONTROLS];
static void *pattern;
static QSplit split_span;
static void *(*match_new)(void *,void *);
static void (*match_free)(void *);
static int (*match)(void *,const char *,size_t,size_t,unsigned,void *,void *);
static size_t *(*bounds)(void *);

static int inkling;

static int init_pattern(void) {
    // PCRE2 UTF and Unicode properties, using the snapshot's Split pattern.
    void *lib=dlopen("libpcre2-8.so.0",RTLD_NOW);
    if (!lib) lib=dlopen("libpcre2-8.dylib",RTLD_NOW);
    if (!lib) return 1;
    void *(*compile)(const char *,size_t,unsigned,int *,size_t *,void *);
    compile=dlsym(lib,"pcre2_compile_8");
    match_new=dlsym(lib,"pcre2_match_data_create_from_pattern_8");
    match_free=dlsym(lib,"pcre2_match_data_free_8");
    match=dlsym(lib,"pcre2_match_8");
    bounds=dlsym(lib,"pcre2_get_ovector_pointer_8");
    if (!compile || !match_new || !match_free || !match || !bounds) return 1;
    const char *re="(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    if (inkling) re=
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int code;
    size_t off;
    pattern=compile(re,strlen(re),0xa0000,&code,&off,NULL);
    return !pattern;
}

#define MASK 524287
static Pair *pair(int a,int b) {
    unsigned i=((unsigned)a*2654435761u+(unsigned)b*7919u)&MASK;
    while (pairs[i].id && (pairs[i].a!=a || pairs[i].b!=b)) i=(i+1)&MASK;
    return pairs+i;
}

typedef struct { char *key; int id; } Symbol;
static Symbol *symbol(Symbol *table, const char *s) {
    unsigned h=0;
    for (int i=0; s[i]; i++) h=h*31+(unsigned char)s[i];
    h&=MASK;
    while (table[h].key && strcmp(table[h].key,s)) h=(h+1)&MASK;
    return table+h;
}

static int merges(const char *path, Symbol *table) {
    FILE *f=fopen(path,"rb");
    if (!f) return 1;
    char line[1024], key[1024];
    int last=255, rows=0;
    while (fgets(line,sizeof(line),f)) {
        if (!strncmp(line,"#version:",9)) continue;
        line[strcspn(line,"\r\n")]=0;
        char *sep=strchr(line,' ');
        if (!sep) break;
        *sep++=0;
        Symbol *a=symbol(table,line), *b=symbol(table,sep);
        strcpy(key,line);
        strcat(key,sep);
        Symbol *ab=symbol(table,key);
        if (!a->key || !b->key || !ab->key || ab->id<last || (!inkling && ab->id==last)) break;
        if (++rows>=MASK || ab->id>=end_text) break;
        Pair *p=pair(a->id,b->id);
        p->a=a->id;
        p->b=b->id;
        p->id=last=ab->id;
    }
    int bad=!feof(f) || last<=255 || (inkling && (last!=199997 || rows!=424413));
    fclose(f);
    return bad;
}

static int vocab(const char *dir, Symbol *table) {
    int decode[324];
    for (int i=0; i<324; i++) decode[i]=-1;
    int extra=256;
    for (int i=0; i<256; i++) {
        int direct=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
        int code=direct ? i : extra++;
        decode[code]=i;
        byte_ids[i]=-1;
    }
    TensorFile f;
    char path[1200];
    snprintf(path,sizeof(path),"%s/vocab.json",dir);
    if (tensor_open(&f,path,1)) return 1;
    Json *j=&f.json;
    for (size_t i=2; i<j->count; i+=2) {
        char *s=json_string(j,i);
        long id=json_integer(j,i+1);
        if (!s || id<0 || id>=(inkling ? num_tokens : end_text) || pieces[id]) return 1;
        Symbol *sym=symbol(table,s);
        if (sym->key) return 1;
        sym->key=s;
        sym->id=id;
        char *p=malloc(strlen(s)+1);
        if (!p) return 1;
        pieces[id]=p;
        int n=0;
        while (*s) {
            unsigned c=(unsigned char)*s++;
            if (c>=128) {
                if (c<194 || c>197 || (*s&192)!=128) return 1;
                c=(c&31)*64+(*s++&63);
            }
            if (c>=324 || decode[c]<0 || n>=128) return 1;
            p[n++]=decode[c];
        }
        p[n]=0;
        if (n==1) byte_ids[(unsigned char)p[0]]=id;
    }
    tensor_close(&f);
    for (int i=0; i<256; i++) if (byte_ids[i]<0) return 1;
    snprintf(path,sizeof(path),"%s/merges.txt",dir);
    if (merges(path,table)) return 1;
    if (inkling) {
        for (int i=0;i<num_tokens;i++) if (!pieces[i]) return 1;
        return strcmp(pieces[200000],"<|message_user|>") ||
            strcmp(pieces[200004],"<|content_text|>") ||
            strcmp(pieces[200006],"<|content_model_end_sampling|>") ||
            strcmp(pieces[200010],"<|end_message|>");
    }
    snprintf(path,sizeof(path),"%s/tokenizer_config.json",dir);
    if (tensor_open(&f,path,1)) return 1;
    size_t added=json_get(j,1,"added_tokens_decoder");
    if (!json_is(j,added,'{')) return 1;
    for (size_t i=added+1; i<j->tokens[added].next; i=j->tokens[i+1].next) {
        char *key=json_string(j,i);
        if (!key) return 1;
        int id=atoi(key);
        free(key);
        char *word=json_string(j,json_get(j,i+1,"content"));
        if (!word || strlen(word)>128 || id<end_text || id>=num_tokens) return 1;
        pieces[id]=word;
        const char *names[]={"<|im_start|>","<|im_end|>","<think>","</think>","<tool_call>","</tool_call>"};
        for (int k=0; k<Q_CONTROLS; k++) if (!strcmp(word,names[k])) controls[k]=id;
    }
    tensor_close(&f);
    for (int k=0; k<Q_CONTROLS; k++) if (!controls[k]) return 1;
    return controls[Q_START]!=end_text+1 || controls[Q_END]!=end_text+2;
}

static int load_profile(const char *dir,int count,int eos,QSplit split) {
    split_span=split;
    end_text=eos;
    num_tokens=count;
    pieces=calloc(count,sizeof(char *));
    pairs=calloc(MASK+1,sizeof(Pair));
    Symbol *table=calloc(MASK+1,sizeof(Symbol));
    if (!pieces || !pairs || !table || (!split && init_pattern())) return 1;
    int bad=vocab(dir,table);
    for (int i=0; i<=MASK; i++) free(table[i].key);
    free(table);
    return bad;
}

int qtoken_load_split(const char *dir,int count,int eos,QSplit split) {
    inkling=0;
    return load_profile(dir,count,eos,split);
}

int qtoken_inkling(const char *dir) {
    inkling=1;
    return load_profile(dir,200058,199998,NULL);
}

int qtoken_load(const char *dir,int count,int eos) {
    return qtoken_load_split(dir,count,eos,NULL);
}

const char *q_piece(int id) {
    if (id<0 || id>=num_tokens || !pieces[id] || !pieces[id][0]) return "\xef\xbf\xbd";
    return pieces[id];
}

// For long spans, a merge can change only its two neighboring pairs.
// Positions never move. Rank ties prefer the leftmost surviving position.
typedef struct { int id,prev,next; } ByteNode;
typedef struct { int rank,left; } Merge;

static int earlier(Merge *a,Merge *b) {
    return a->rank<b->rank || (a->rank==b->rank && a->left<b->left);
}

static void candidate(Merge *heap,int *count,ByteNode *nodes,int i) {
    if (i<0 || nodes[i].next<0) return;
    int rank=pair(nodes[i].id,nodes[nodes[i].next].id)->id;
    if (!rank) return;
    Merge m={rank,i};
    int j=(*count)++;
    while (j && earlier(&m,&heap[(j-1)/2])) {
        heap[j]=heap[(j-1)/2];
        j=(j-1)/2;
    }
    heap[j]=m;
}

static int long_span(const char *s,int len,int *out,int cap) {
    if (len>128L*cap) return -1;
    ByteNode *nodes=malloc(len*sizeof(ByteNode));
    // At most len-1 initial pairs, plus one net entry per merge.
    Merge *heap=malloc(2*len*sizeof(Merge));
    if (!nodes || !heap) { free(nodes); free(heap); return -2; }
    int count=0;
    for (int i=0; i<len; i++) {
        nodes[i].id=byte_ids[(unsigned char)s[i]];
        nodes[i].prev=i-1;
        nodes[i].next=i+1<len ? i+1 : -1;
        candidate(heap,&count,nodes,i-1);
    }
    int live=len;
    while (count) {
        Merge m=heap[0], tail=heap[--count];
        int i=0;
        while (2*i+1<count) {
            int k=2*i+1;
            if (k+1<count && earlier(heap+k+1,heap+k)) k++;
            if (!earlier(heap+k,&tail)) break;
            heap[i]=heap[k];
            i=k;
        }
        heap[i]=tail;
        int a=m.left, b=nodes[a].next;
        if (b<0 || pair(nodes[a].id,nodes[b].id)->id!=m.rank) continue;
        nodes[a].id=m.rank;
        int next=nodes[b].next;
        nodes[a].next=next;
        nodes[b].next=-1;
        if (next>=0) nodes[next].prev=a;
        live--;
        candidate(heap,&count,nodes,nodes[a].prev);
        candidate(heap,&count,nodes,a);
    }
    int n=0;
    if (live<=cap) for (int i=0; i>=0; i=nodes[i].next) out[n++]=nodes[i].id;
    free(heap);
    free(nodes);
    return live<=cap ? n : -1;
}

static int encode_span(const char *s,int len,int *out,int cap) {
    if (len>256) return long_span(s,len,out,cap);
    int ids[256];
    for (int i=0; i<len; i++) ids[i]=byte_ids[(unsigned char)s[i]];
    while (len>1) {
        int rank=end_text, best=-1;
        for (int i=0; i<len-1; i++) {
            int id=pair(ids[i],ids[i+1])->id;
            if (id && id<rank) { best=i; rank=id; }
        }
        if (best<0) break;
        ids[best]=rank;
        len--;
        memmove(ids+best+1,ids+best+2,(len-best-1)*sizeof(int));
    }
    if (len>cap) return -1;
    memcpy(out,ids,len*sizeof(int));
    return len;
}

int q_tokens(QTokens *t,int capacity) {
    t->count=0;
    t->overflow=0;
    t->capacity=capacity;
    t->ids=malloc(capacity*sizeof(int));
    t->match=split_span ? NULL : match_new(pattern,NULL);
    return !t->ids || (!split_span && !t->match);
}

void q_tokens_free(QTokens *t) {
    free(t->ids);
    if (t->match) match_free(t->match);
}

int q_control(int kind) { return controls[kind]; }

int q_special(QTokens *t,int kind) {
    if (t->count>=t->capacity) { t->overflow=1; return 1; }
    t->ids[t->count++]=controls[kind];
    return 0;
}

// Only the template can insert control IDs. Untrusted text goes through
// byte-level BPE even when it spells the name of a special token.
int q_text(QTokens *t,const char *s) {
    size_t pos=0, len=strlen(s);
    while (pos<len) {
        size_t width;
        if (split_span) {
            if (len-pos>2147483647) return 1;
            width=split_span(s+pos,len-pos);
            if (!width || width>len-pos) return 1;
        } else {
            // The first anchored match validates the entire UTF-8 subject.
            // Subsequent offsets are character boundaries from that same match loop.
            unsigned flags=pos ? 0xc0000000u : 0x80000000u;
            if (match(pattern,s,len,pos,flags,t->match,NULL)<1) return 1;
            size_t *range=bounds(t->match);
            if (range[0]!=pos || range[1]<=pos || range[1]>len) return 1;
            width=range[1]-pos;
        }
        int n=encode_span(s+pos,width,t->ids+t->count,t->capacity-t->count);
        if (n<0) { t->overflow=n==-1; return 1; }
        t->count+=n;
        pos+=width;
    }
    return 0;
}
