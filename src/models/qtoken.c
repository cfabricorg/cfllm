// Shared byte-level BPE. Each profile supplies vocabulary IDs and a splitter.
#include "qtoken.h"
#include "q4gguf.h"
#include "../speculative.h"
#include "json.h"
#include "qwen4.h"
#include "safetensors.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bpe.h"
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

static int init_pattern(int harmony) {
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
    if (harmony) re=
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int code;
    size_t off;
    pattern=compile(re,strlen(re),0xa0000,&code,&off,NULL);
    return !pattern;
}

static Pair *pair(int a,int b) { return bpe_pair(pairs,a,b); }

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

static void byte_map(int *decode) {
    for (int i=0; i<324; i++) decode[i]=-1;
    int extra=256;
    for (int i=0; i<256; i++) {
        int direct=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
        int code=direct ? i : extra++;
        decode[code]=i;
        byte_ids[i]=-1;
    }
}

static int piece(int id,const char *s,const int *decode) {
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
    return 0;
}

// o200k ranks are the ordinary token IDs. Index all valid lower-rank
// splits, keeping Harmony control symbols outside the byte-pair encoder.
int gpt_tokenizer(const void *mapping,long size,long offset) {
    if (!mapping || offset<0 || init_pattern(1)) return 1;
    split_span=NULL;
    num_tokens=end_text=199998;
    int decode[324];
    byte_map(decode);
    pieces=calloc(num_tokens,sizeof(char *));
    pairs=calloc(MASK+1,sizeof(Pair));
    Symbol *table=calloc(MASK+1,sizeof(Symbol));
    int bad=1,count=0;
    if (!pieces || !pairs || !table) goto done;
    for (int id=0;id<num_tokens;id++) {
        long len;
        if (offset>size-8) goto done;
        memcpy(&len,(const char *)mapping+offset,8);
        offset+=8;
        if (len<=0 || len>256 || len>size-offset) goto done;
        char word[257];
        memcpy(word,(const char *)mapping+offset,len);
        offset+=len;
        word[len]=0;
        if (memchr(word,0,len) || piece(id,word,decode)) goto done;
        Symbol *sym=symbol(table,word);
        if (sym->key || !(sym->key=strdup(word))) goto done;
        sym->id=id;
        for (int i=1;i<len;i++) {
            if ((word[i]&192)==128) continue;
            char saved=word[i];
            word[i]=0;
            Symbol *a=symbol(table,word);
            word[i]=saved;
            if (!a->key) continue;
            Symbol *b=symbol(table,word+i);
            if (!b->key) continue;
            if (++count>480000) goto done;
            Pair *p=pair(a->id,b->id);
            *p=(Pair){a->id,b->id,id};
        }
    }
    for (int i=0;i<256;i++) if (byte_ids[i]<0) goto done;
    bad=0;
done:
    if (table) for (int i=0;i<=MASK;i++) free(table[i].key);
    free(table);
    return bad;
}

static void control(int id,const char *word) {
    const char *names[]={"<|im_start|>","<|im_end|>","<think>","</think>","<tool_call>","</tool_call>"};
    for (int k=0; k<Q_CONTROLS; k++) if (!strcmp(word,names[k])) controls[k]=id;
}

int q4_tokenizer(FILE *f,const GgufInfo *info) {
    if (info->vocab!=248320 || !info->tokens || !info->merges ||
        info->pairs<1 || info->pairs>=MASK || init_pattern(0)) return 1;
    end_text=248044;
    num_tokens=info->vocab;
    split_span=NULL;
    inkling=0;
    int decode[324],bad=1;
    byte_map(decode);
    pieces=calloc(num_tokens,sizeof(char *));
    pairs=calloc(MASK+1,sizeof(Pair));
    Symbol *table=calloc(MASK+1,sizeof(Symbol));
    if (!pieces || !pairs || !table || fseek(f,info->tokens,SEEK_SET)) goto done;
    char word[1024];
    for (int id=0;id<num_tokens;id++) {
        if (gguf_string(f,word,sizeof(word)) || !*word) goto done;
        if (id>=end_text) {
            if (!(pieces[id]=strdup(word))) goto done;
            control(id,word);
        } else {
            Symbol *sym=symbol(table,word);
            if (sym->key || !(sym->key=strdup(word)) || piece(id,word,decode)) goto done;
            sym->id=id;
        }
    }
    for (int i=0;i<256;i++) if (byte_ids[i]<0) goto done;
    for (int i=0;i<Q_CONTROLS;i++) if (!controls[i]) goto done;
    if (controls[Q_START]!=end_text+1 || controls[Q_END]!=end_text+2 ||
        fseek(f,info->merges,SEEK_SET)) goto done;
    for (int rank=1;rank<=info->pairs;rank++) {
        if (gguf_string(f,word,sizeof(word))) goto done;
        char *sep=strchr(word,' ');
        if (!sep) goto done;
        *sep=0;
        Symbol *a=symbol(table,word),*b=symbol(table,sep+1);
        memmove(sep,sep+1,strlen(sep+1)+1);
        Symbol *ab=symbol(table,word);
        if (!a->key || !b->key || !ab->key || !ab->id) goto done;
        Pair *p=pair(a->id,b->id);
        if (p->id) goto done;
        *p=(Pair){a->id,b->id,ab->id,rank};
    }
    bad=0;
done:
    if (table) for (int i=0;i<=MASK;i++) free(table[i].key);
    free(table);
    return bad;
}

static int vocab(const char *dir, Symbol *table) {
    int decode[324];
    byte_map(decode);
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
        if (piece(id,s,decode)) return 1;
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
        control(id,word);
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
    if (!pieces || !pairs || !table || (!split && init_pattern(inkling))) return 1;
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

int q_encode_draft(const void *unused,const char *text,int *ids,int cap) {
    (void)unused;
    QTokens t={0};
    int bad=q_tokens(&t,cap) || q_text(&t,text);
    int n=bad ? 0 : t.count;
    if (n) memcpy(ids,t.ids,n*sizeof(int));
    q_tokens_free(&t);
    return n;
}

int q_code_part(const void *unused,int id) {
    return cf_code_part(q_piece(id));
}

// Re-tokenize a literal without the preceding space from the user
// sentence. The same word can occupy several different BPE tokens in
// quoted JSON. Never manufacture control IDs from user text.
int q_literal(const void *unused,const int *ids,int n,int *out,int capacity,int lower) {
    char text[256];
    int used=0;
    for (int i=0;i<n;i++) {
        const char *p=q_piece(ids[i]);
        if (!i && *p==' ') p++;
        for (;*p;p++) {
            if (used>=sizeof(text)-1 || (unsigned char)*p<32 || *p=='"' || *p=='\\') return 0;
            text[used++]=lower && *p>='A' && *p<='Z' ? *p+'a'-'A' : *p;
        }
    }
    text[used]=0;
    return used ? q_encode_draft(unused,text,out,capacity) : 0;
}

const char *q_piece(int id) {
    if (id<0 || id>=num_tokens || !pieces[id] || !pieces[id][0]) return "\xef\xbf\xbd";
    return pieces[id];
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
        int n=bpe_encode(pairs,byte_ids,s+pos,width,t->ids+t->count,t->capacity-t->count);
        if (n<0) { t->overflow=n==-1; return 1; }
        t->count+=n;
        pos+=width;
    }
    return 0;
}

// The guide has converted tool calls and observations to role-tagged text.
int q_history(QTokens *t,const char *body,QTurn turn) {
    Json j;
    if (!json_parse(&j,body)) return 1;
    size_t messages=json_get(&j,1,"messages");
    int bad=0,user=0;
    for (size_t i=json_first(&j,messages);i && !bad;i=json_next(&j,messages,i)) {
        char *role=json_string(&j,json_get(&j,i,"role"));
        char *text=json_string(&j,json_get(&j,i,"content"));
        if (!role || !text || (strcmp(role,"user") && strcmp(role,"assistant") &&
            strcmp(role,"system") && strcmp(role,"developer"))) bad=1;
        else {
            user=!strcmp(role,"user");
            bad=turn(t,role,text);
        }
        free(text);
        free(role);
    }
    json_free(&j);
    return bad || !user;
}
