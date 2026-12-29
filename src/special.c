// Inspect tokenizer metadata independently of decoder support or device setup.
#include "vocabulary.h"
#include "config.h"
#include "pull.h"
#include "models/gguf.h"
#include "models/gemma4.h"
#include "models/inkling.h"
#include "models/safetensors.h"
#include "models/stories.h"
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void vocabulary_free(Vocabulary *v) {
    for (int i=0;i<v->size;i++) {
        Word *w=v->words+i;
        if (w->text!=w->spelling) free(w->text);
        free(w->spelling);
    }
    free(v->words);
    memset(v,0,sizeof(*v));
}

static int add(Vocabulary *v,long id,const char *kind,const char *word,int bytes,int fragment) {
    if (id<0 || id>=1048576 || !word) return 1;
    if (id>=v->capacity) {
        int n=v->capacity ? v->capacity : 512;
        while (id>=n) n*=2;
        Word *p=realloc(v->words,n*sizeof(Word));
        if (!p) return 1;
        memset(p+v->capacity,0,(n-v->capacity)*sizeof(Word));
        v->words=p;
        v->capacity=n;
    }
    if (id>=v->size) v->size=id+1;
    Word *w=v->words+id;
    if (w->spelling) {
        if (!kind || strcmp(w->spelling,word)) return 1;
        if (w->text!=w->spelling) free(w->text);
    } else if (!(w->spelling=strdup(word))) return 1;
    w->kind=kind;
    return word_decode(w,bytes,fragment);
}

typedef struct {
    int *types;
    long count;
    Vocabulary *v;
    char model[128];
} Special;

// Token types, strings and named IDs can occur in any order in the header.
static int metadata(FILE *f,const char *key,unsigned type,void *arg) {
    Special *s=arg;
    Vocabulary *v=s->v;
    if (!strcmp(key,"tokenizer.ggml.model"))
        return type!=8 || gguf_string(f,s->model,sizeof(s->model)) ? -1 : 1;
    if (!strcmp(key,"tokenizer.ggml.token_type")) {
        unsigned kind;
        if (s->types || type!=9 || fread(&kind,4,1,f)!=1 || (kind!=5 && kind!=4) ||
            fread(&s->count,8,1,f)!=1 || s->count<1 || s->count>GGUF_MAX_ARRAY) return -1;
        s->types=malloc(4*s->count);
        return s->types && fread(s->types,4,s->count,f)==s->count ? 1 : -1;
    }
    if (strncmp(key,"tokenizer.ggml.",15)) return 0;
    const char *name=key+15;
    size_t n=strlen(name);
    if (n<=9 || strcmp(name+n-9,"_token_id")) return 0;
    unsigned id;
    if ((type!=4 && type!=5) || fread(&id,4,1,f)!=1) return -1;
    if (id==0xffffffffu) return 1; // Unset in older GGUFs.
    n-=9;
    if (v->named>=64 || n>=64 || strspn(name,"abcdefghijklmnopqrstuvwxyz0123456789_")<n) return -1;
    v->ids[v->named]=id;
    memcpy(v->names[v->named++],name,n);
    return 1;
}

static int gguf_vocab(Vocabulary *v,const char *path) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    Special s={.v=v};
    GgufInfo info;
    int bad=1;
    char *word=NULL;
    if (gguf_header(f,&info,metadata,&s) || !info.tokens || !info.vocab || info.vocab>1048576 ||
        (s.types && s.count!=info.vocab) || fseek(f,info.tokens,SEEK_SET)) goto done;
    for (int k=0;k<v->named;k++) if (v->ids[k]>=info.vocab) goto done;
    int gemma=!strcmp(info.arch,"gemma4");
    word=malloc(GGUF_MAX_STRING+1);
    if (!word) goto done;
    for (long i=0;i<info.vocab;i++) {
        if (gguf_string(f,word,GGUF_MAX_STRING+1)) goto done;
        int type=s.types ? s.types[i] : 0;
        const char *kind=type==2 ? "unknown" : type==3 ? "control" :
                         type==4 ? "user-defined" : type==5 ? "unused" : NULL;
        // The Gemma tokenizer reserves this range even when the file
        // labels <eos> and unused template slots as ordinary text.
        if (gemma && !kind && i<G4_FIRST_TEXT) kind=i==1 ? "stop" : "reserved";
        for (int k=0;!kind && k<v->named;k++) if (v->ids[k]==i) kind="named";
        if (info.vocab==512 && i<3 && !kind) kind=i==0 ? "unknown" : i==1 ? "bos" : "eos";
        if (!kind && (!strcmp(info.arch,"gptoss") || !strcmp(info.arch,"gpt-oss")) && i>=199998) kind="reserved";
        if (add(v,i,kind,word,!strcmp(s.model,"gpt2"),type==6)) goto done;
    }
    bad=0;
done:
    free(word);
    free(s.types);
    fclose(f);
    if (bad) fprintf(stderr,"Missing or invalid tokenizer metadata in %s\n",path);
    return bad;
}

static long added_id(Json *j,size_t index) {
    char *key=json_string(j,index);
    long id=-1;
    if (key && *key && strlen(key)<=9 && !key[strspn(key,"0123456789")]) id=strtol(key,NULL,10);
    free(key);
    return id;
}

// Named tokens may already belong to the base vocabulary and need not
// appear in either added-token table. Multiple roles can share one ID.
static void named_word(Vocabulary *v,Json *j,size_t item,const char *role) {
    if (json_is(j,item,'{')) item=json_get(j,item,"content");
    char *text=json_string(j,item);
    if (!text) return;
    for (int id=0;id<v->size;id++) {
        Word *w=v->words+id;
        if (!w->spelling || strcmp(w->spelling,text)) continue;
        if (!w->kind) {
            if (w->text!=w->spelling) free(w->text);
            w->kind="named";
            word_decode(w,0,0);
        }
        if (!role) break;
        int k=0;
        while (k<v->named && (v->ids[k]!=id || strcmp(v->names[k],role))) k++;
        if (k==v->named && k<64) {
            v->ids[k]=id;
            strcpy(v->names[v->named++],role);
        }
        break;
    }
    free(text);
}

static void named_tokens(Vocabulary *v,Json *j) {
    const char *names[]={"bos","eos","pad","unk","sep","cls","mask",NULL};
    for (int i=0;names[i];i++) {
        char key[32];
        snprintf(key,sizeof(key),"%s_token",names[i]);
        named_word(v,j,json_get(j,1,key),names[i]);
    }
    size_t list=json_get(j,1,"additional_special_tokens");
    for (size_t i=json_first(j,list);i;i=json_next(j,list,i)) named_word(v,j,i,NULL);
    size_t extra=json_get(j,1,"extra_special_tokens");
    if (json_is(j,extra,'{')) for (size_t i=extra+1;i<j->tokens[extra].next;i=j->tokens[i+1].next)
        named_word(v,j,i+1,NULL);
}

// Large BPE merge arrays alone can exhaust the JSON parser's token
// budget. Inspection needs the vocab and added tokens, never merge ranks.
static void skip_merges(char *text) {
    const char *spaces=" \t\r\n";
    char *p=text;
    while ((p=strstr(p,"\"merges\""))) {
        p+=8;
        p+=strspn(p,spaces);
        if (*p!=':') continue;
        p++;
        p+=strspn(p,spaces);
        if (*p!='[') continue;
        char *start=++p;
        int depth=1,quoted=0;
        for (;*p;p++) {
            if (quoted && *p=='\\' && p[1]) p++;
            else if (*p=='"') quoted=!quoted;
            else if (!quoted && *p=='[') depth++;
            else if (!quoted && *p==']' && !--depth) {
                memset(start,' ',p-start);
                return;
            }
        }
    }
}

static int json_vocab(Vocabulary *v,const char *path,int file,int ink) {
    FILE *in=fopen(path,"rb");
    if (!in) { perror(path); return 1; }
    long n=fseek(in,0,SEEK_END) ? 0 : ftell(in);
    char *data=n>1 && n<=33554432 ? malloc(n+1) : NULL;
    int bad=!data || fseek(in,0,SEEK_SET) || fread(data,1,n,in)!=n || memchr(data,0,n);
    fclose(in);
    if (bad) { free(data); fprintf(stderr,"Cannot read %s\n",path); return 1; }
    data[n]=0;
    if (file==1) skip_merges(data);
    Json parsed;
    Json *j=&parsed;
    if (!json_parse(j,data) || !json_is(j,1,'{')) {
        json_free(j);
        free(data);
        fprintf(stderr,"Invalid tokenizer metadata in %s\n",path);
        return 1;
    }
    size_t words=file==0 ? 1 : file==1 ? json_get(j,json_get(j,1,"model"),"vocab") : 0;
    if (file==1 && v->size) words=0;
    if (words && !json_is(j,words,'{')) bad=1;
    int bytes=file==0 || strstr(data,"ByteLevel")!=NULL;
    if (words) for (size_t i=words+1;!bad && i<j->tokens[words].next;i=j->tokens[i+1].next) {
        long id=json_integer(j,i+1);
        char *word=json_string(j,i);
        bad=add(v,id,ink && id>=199998 ? "control" : NULL,word,bytes,0);
        free(word);
    }
    int config=file>=2;
    size_t added=file ? json_get(j,1,config ? "added_tokens_decoder" : "added_tokens") : 0;
    if (added && !json_is(j,added,config ? '{' : '[')) bad=1;
    if (added) for (size_t i=added+1;!bad && i<j->tokens[added].next;) {
        size_t item=config ? i+1 : i;
        long id=config ? added_id(j,i) : json_integer(j,json_get(j,item,"id"));
        char *word=json_string(j,json_get(j,item,"content"));
        size_t special=json_get(j,item,"special");
        bad=(special && !json_is(j,special,'t') && !json_is(j,special,'f')) ||
            add(v,id,json_is(j,special,'t') ? "special" : "added",word,0,0);
        free(word);
        i=j->tokens[item].next;
    }
    if (config && !bad) named_tokens(v,j);
    json_free(j);
    free(data);
    if (bad) fprintf(stderr,"Invalid tokenizer entries in %s\n",path);
    return bad;
}

static int directory(Vocabulary *v,const char *dir) {
    char path[1200];
    const char *names[]={"vocab.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json"};
    for (int i=0;i<4;i++) {
        if (snprintf(path,sizeof(path),"%s/%s",dir,names[i])>=sizeof(path)) return 1;
        if (access(path,F_OK)) continue;
        if (json_vocab(v,path,i,0)) return 1;
    }
    if (!v->size) fprintf(stderr,"No vocabulary in %s\n",dir);
    return !v->size;
}

static int ink_vocab(Vocabulary *v,const char *path) {
    const char *slash=strrchr(path,'/');
    int n=slash ? slash-path+1 : 0;
    char vocab[1200];
    if (snprintf(vocab,sizeof(vocab),"%.*sstrata-tokenizer/vocab.json",n,path)>=sizeof(vocab)) return 1;
    if (json_vocab(v,vocab,0,1) || v->size!=INK_V) return 1;
    for (int id=199998;id<INK_V;id++) if (!v->words[id].kind) return 1;
    return 0;
}

static int story_vocab_file(Vocabulary *v,const char *path) {
    char words[512][8];
    if (stories_vocabulary(path,words)) return 1;
    const char *kinds[]={"unknown","bos","eos"};
    for (int i=0;i<512;i++)
        if (add(v,i,i<3 ? kinds[i] : NULL,words[i],0,i>=3 && i<259)) return 1;
    return 0;
}

int vocabulary_load(Vocabulary *v,const char *source) {
    char target[1024];
    return vocabulary_target(v,source,target,NULL);
}

// Keep the target path separate from a profile's tokenizer and draft.
int vocabulary_target(Vocabulary *v,const char *source,char target[1024],int *disabled) {
    char cache[1024];
    const char *path=model_path(source,cache);
    if (!path || strlen(path)>=1024) return 1;
    strcpy(target,path);
    struct stat st;
    if (!stat(path,&st) && S_ISDIR(st.st_mode)) return directory(v,path);
    if (!strcmp(path,"inkling:sq15")) return ink_vocab(v,INK_PATH);
    const char *ext=strrchr(path,'.');
    if (ext && !strcmp(ext,".strata")) return ink_vocab(v,path);
    if (gguf_magic(path) || (ext && !strcmp(ext,".gguf"))) return gguf_vocab(v,path);
    if (ext && (!strcmp(ext,".bin") || !strcmp(ext,".safetensors"))) {
        char tokenizer[1200];
        const char *slash=strrchr(path,'/');
        int n=slash ? slash-path+1 : 0;
        if (snprintf(tokenizer,sizeof(tokenizer),"%.*stok512.bin",n,path)>=sizeof(tokenizer)) return 1;
        if (!strcmp(ext,".safetensors") && access(tokenizer,F_OK)) {
            if (n) tokenizer[n]=0;
            return directory(v,n ? tokenizer : ".");
        }
        return story_vocab_file(v,tokenizer);
    }
    Config cfg={0};
    if (read_config(path,&cfg)) return 1;
    if (disabled) *disabled=cfg.drop_caps;
    strcpy(target,cfg.weights);
    if (cfg.snapshot) return directory(v,cfg.tokenizer);
    if (cfg.profile==PROFILE_QWEN3) return directory(v,cfg.weights);
    if (cfg.profile==PROFILE_INKLING) return ink_vocab(v,cfg.weights);
    if (*cfg.tokenizer) return story_vocab_file(v,cfg.tokenizer);
    if (!*cfg.weights) { fprintf(stderr,"No local tokenizer in %s\n",path); return 1; }
    path=model_path(cfg.weights,cache);
    if (!path) return 1;
    strcpy(target,path);
    return gguf_vocab(v,path);
}
