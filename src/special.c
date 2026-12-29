// Inspect tokenizer metadata independently of decoder support or device setup.
#include "cli.h"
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

static void token(long id,const char *kind,const char *word) {
    printf("%ld\t%s\t",id,kind);
    json_quote(stdout,word);
}

typedef struct {
    int *types;
    long count;
    unsigned ids[64];
    char names[64][64];
    int named;
} Special;

// Token types, strings and named IDs can occur in any order in the header.
static int metadata(FILE *f,const char *key,unsigned type,void *arg) {
    Special *s=arg;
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
    if (s->named>=64 || n>=64 || strspn(name,"abcdefghijklmnopqrstuvwxyz0123456789_")<n) return -1;
    s->ids[s->named]=id;
    memcpy(s->names[s->named++],name,n);
    return 1;
}

static int gguf_special(const char *path) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    Special s={0};
    GgufInfo info;
    int bad=1,found=0;
    char *word=NULL;
    if (gguf_header(f,&info,metadata,&s) || !info.tokens || !info.vocab ||
        (s.types && s.count!=info.vocab) || fseek(f,info.tokens,SEEK_SET)) goto done;
    for (int k=0;k<s.named;k++) if (s.ids[k]>=info.vocab) goto done;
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
        for (int k=0;!kind && k<s.named;k++) if (s.ids[k]==i) kind="named";
        if (!kind) continue;
        token(i,kind,word);
        for (int k=0;k<s.named;k++) if (s.ids[k]==i) printf("\t%s",s.names[k]);
        putchar('\n');
        found++;
    }
    bad=!found;
done:
    free(word);
    free(s.types);
    fclose(f);
    if (bad) fprintf(stderr,"Missing or invalid special token metadata in %s\n",path);
    return bad;
}

static long added_id(Json *j,size_t index) {
    char *key=json_string(j,index);
    long id=-1;
    if (key && *key && strlen(key)<=9 && !key[strspn(key,"0123456789")]) id=strtol(key,NULL,10);
    free(key);
    return id;
}

static int added_tokens(const char *dir) {
    char path[1200];
    if (snprintf(path,sizeof(path),"%s/tokenizer_config.json",dir)>=sizeof(path)) return 1;
    int config=!access(path,F_OK);
    if (!config) snprintf(path,sizeof(path),"%s/tokenizer.json",dir);
    TensorFile f;
    Json *j=&f.json;
    if (tensor_open(&f,path,1)) return 1;
    size_t added=json_get(j,1,config ? "added_tokens_decoder" : "added_tokens");
    int bad=!json_is(j,added,config ? '{' : '[') || j->tokens[added].next==added+1;
    for (size_t i=added+1;!bad && i<j->tokens[added].next;) {
        size_t item=config ? i+1 : i;
        long id=config ? added_id(j,i) : json_integer(j,json_get(j,item,"id"));
        char *word=json_string(j,json_get(j,item,"content"));
        size_t special=json_get(j,item,"special");
        bad=id<0 || !word || (special && !json_is(j,special,'t') && !json_is(j,special,'f'));
        if (!bad) {
            token(id,json_is(j,special,'t') ? "special" : "added",word);
            putchar('\n');
        }
        free(word);
        i=j->tokens[item].next;
    }
    tensor_close(&f);
    if (bad) fprintf(stderr,"Missing or invalid added tokens in %s\n",path);
    return bad;
}

static int ink_special(const char *path) {
    const char *slash=strrchr(path,'/');
    int n=slash ? slash-path+1 : 0;
    char vocab[1200];
    if (snprintf(vocab,sizeof(vocab),"%.*sstrata-tokenizer/vocab.json",n,path)>=sizeof(vocab)) return 1;
    TensorFile f;
    if (tensor_open(&f,vocab,1)) return 1;
    Json *j=&f.json;
    // The SQ15 pack reserves all IDs after its ordinary o200k merges.
    size_t words[INK_V-199998]={0};
    for (size_t i=2;i<j->count;i=j->tokens[i+1].next) {
        long id=json_integer(j,i+1);
        if (id<199998 || id>=INK_V) continue;
        words[id-199998]=i;
    }
    int bad=0;
    for (int id=199998;id<INK_V;id++) {
        char *word=json_string(j,words[id-199998]);
        if (!word) { bad=1; break; }
        token(id,"control",word);
        putchar('\n');
        free(word);
    }
    tensor_close(&f);
    if (bad) fprintf(stderr,"Incomplete Inkling vocabulary in %s\n",vocab);
    return bad;
}

int inspect_special(const char *source) {
    char cache[1024];
    const char *path=model_path(source,cache);
    if (!path) return 1;
    struct stat st;
    if (!stat(path,&st) && S_ISDIR(st.st_mode)) return added_tokens(path);
    if (!strcmp(path,"inkling:sq15")) return ink_special(INK_PATH);
    const char *ext=strrchr(path,'.');
    if (ext && !strcmp(ext,".strata")) return ink_special(path);
    if (gguf_magic(path) || (ext && !strcmp(ext,".gguf"))) return gguf_special(path);
    if (ext && (!strcmp(ext,".bin") || !strcmp(ext,".safetensors"))) {
        char tokenizer[1200];
        const char *slash=strrchr(path,'/');
        int n=slash ? slash-path+1 : 0;
        if (snprintf(tokenizer,sizeof(tokenizer),"%.*stok512.bin",n,path)>=sizeof(tokenizer)) return 1;
        if (!strcmp(ext,".safetensors") && access(tokenizer,F_OK)) {
            if (n) tokenizer[n]=0;
            return added_tokens(n ? tokenizer : ".");
        }
        return stories_special(tokenizer);
    }
    Config cfg={0};
    if (read_config(path,&cfg)) return 1;
    if (cfg.snapshot) return added_tokens(cfg.tokenizer);
    if (cfg.profile==PROFILE_QWEN3) return added_tokens(cfg.weights);
    if (cfg.profile==PROFILE_INKLING) return ink_special(cfg.weights);
    if (*cfg.tokenizer) return stories_special(cfg.tokenizer);
    if (!*cfg.weights) { fprintf(stderr,"No local tokenizer in %s\n",path); return 1; }
    path=model_path(cfg.weights,cache);
    return !path || gguf_special(path);
}
