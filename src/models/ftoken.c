#include "ftoken.h"
#include "bpe.h"
#include <dlfcn.h>

struct FlashTokens {
    const FlashShape *s;
    Pair *pairs;
    int bytes[256],ordinary;
    char **pieces;
    void *lib,*pattern;
    void *(*create)(void *,void *);
    void (*release)(void *),(*destroy)(void *);
    int (*match)(void *,const char *,size_t,size_t,unsigned,void *,void *);
    size_t *(*range)(void *);
};

static int splitter(FlashTokens *t) {
    t->lib=dlopen("libpcre2-8.so.0",RTLD_NOW);
    if (!t->lib) t->lib=dlopen("libpcre2-8.dylib",RTLD_NOW);
    if (!t->lib) return 1;
    void *(*compile)(const char *,size_t,unsigned,int *,size_t *,void *);
    compile=dlsym(t->lib,"pcre2_compile_8");
    t->create=dlsym(t->lib,"pcre2_match_data_create_from_pattern_8");
    t->release=dlsym(t->lib,"pcre2_match_data_free_8");
    t->destroy=dlsym(t->lib,"pcre2_code_free_8");
    t->match=dlsym(t->lib,"pcre2_match_8");
    t->range=dlsym(t->lib,"pcre2_get_ovector_pointer_8");
    if (!compile || !t->create || !t->release || !t->destroy || !t->match || !t->range) return 1;
    const char *re=t->s->family<=FLASH_REKA || t->s->family==FLASH_LLAMA3 ?
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" :
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    size_t at;
    int err;
    t->pattern=compile(re,strlen(re),0xa0000,&err,&at,NULL);
    return !t->pattern;
}

static int read_word(const Flash *m,long *off,char *out) {
    long n;
    if (*off<0 || *off>m->size-8) return 1;
    const char *p=(const char *)m->map+*off;
    memcpy(&n,p,8);
    if (n<1 || n>2048 || n>m->size-*off-8 || memchr(p+8,0,n)) return 1;
    memcpy(out,p+8,n);
    out[n]=0;
    *off+=8+n;
    return 0;
}

static int *lookup(FlashTokens *t,int *table,const char *word) {
    unsigned h=0;
    for (int i=0;word[i];i++) h=h*31+(unsigned char)word[i];
    h&=MASK;
    while (table[h] && strcmp(t->pieces[table[h]-1],word)) h=(h+1)&MASK;
    return table+h;
}

static int vocab(FlashTokens *t,const Flash *m,int *table) {
    char word[2049],joined[2049];
    long off=m->info.tokens;
    for (int i=0;i<t->s->vocab;i++) {
        if (read_word(m,&off,word)) return 1;
        if (t->s->family==FLASH_LLAMA3 &&
            ((i==128000 && strcmp(word,"<|begin_of_text|>")) || (i==128001 && strcmp(word,"<|end_of_text|>")) ||
             (i==128006 && strcmp(word,"<|start_header_id|>")) || (i==128007 && strcmp(word,"<|end_header_id|>")) ||
             (i==128009 && strcmp(word,"<|eot_id|>")))) return 1;
        if (i>=t->ordinary) continue;
        int *slot=lookup(t,table,word);
        if (*slot || !(t->pieces[i]=strdup(word))) return 1;
        *slot=i+1;
    }
    off=m->info.merges;
    for (int i=0;i<m->info.pairs;i++) {
        if (read_word(m,&off,word)) return 1;
        char *sep=strchr(word,' ');
        if (!sep) return 1;
        *sep++=0;
        strcpy(joined,word);
        strcat(joined,sep);
        int a=*lookup(t,table,word)-1,b=*lookup(t,table,sep)-1,c=*lookup(t,table,joined)-1;
        if (a<0 || b<0 || c<=0) return 1;
        Pair *p=bpe_pair(t->pairs,a,b);
        if (p->id) return 1;
        *p=(Pair){a,b,c,i+1};
    }
    int decode[324],extra=256;
    for (int i=0;i<324;i++) decode[i]=-1;
    for (int i=0;i<256;i++) {
        int direct=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
        decode[direct ? i : extra++]=i;
        t->bytes[i]=-1;
    }
    for (int i=0;i<t->ordinary;i++) {
        char *p=t->pieces[i],*q=p;
        while (*p) {
            unsigned c=(unsigned char)*p++;
            if (c>=128) {
                if (c<194 || c>197 || (*p&192)!=128) return 1;
                c=(c&31)*64+(*p++&63);
            }
            if (c>=324 || decode[c]<0) return 1;
            *q++=decode[c];
        }
        *q=0;
        if (q-t->pieces[i]>512) return 1;
        if (q-t->pieces[i]==1) t->bytes[(unsigned char)t->pieces[i][0]]=i;
    }
    for (int i=0;i<256;i++) if (t->bytes[i]<0) return 1;
    return 0;
}

void ft_close(FlashTokens *t) {
    if (!t) return;
    if (t->pieces) for (int i=0;i<t->ordinary;i++) free(t->pieces[i]);
    if (t->pattern) t->destroy(t->pattern);
    if (t->lib) dlclose(t->lib);
    free(t->pieces);
    free(t->pairs);
    free(t);
}

FlashTokens *ft_open(const Flash *m) {
    FlashTokens *t=calloc(1,sizeof(FlashTokens));
    if (!t) return NULL;
    t->s=m->shape;
    int f=t->s->family;
    t->ordinary=f==FLASH_LLAMA3 ? 128000 : f==FLASH_REKA ? 100256 : f==FLASH_HYBRID ? 248044 : f<=FLASH_V ? t->s->eos : 151643;
    int *table=calloc(MASK+1,sizeof(int));
    t->pairs=calloc(MASK+1,sizeof(Pair));
    t->pieces=calloc(t->ordinary,sizeof(char *));
    int bad=!table || !t->pairs || !t->pieces || splitter(t) || vocab(t,m,table);
    free(table);
    if (bad) {
        fprintf(stderr,"Invalid Flash BPE vocabulary or PCRE2 unavailable\n");
        ft_close(t);
        return NULL;
    }
    return t;
}

int ft_stop(const FlashTokens *t,int id) {
    if (id==t->s->eos) return 1;
    if (t->s->family==FLASH_LLAMA3) return id==128001 || id==128008 || id==128009;
    if (t->s->family<=FLASH_V) return id==t->ordinary+7 || id==t->ordinary+9;
    if (t->s->family==FLASH_REKA) return 0;
    return id==t->ordinary || id==t->ordinary+2;
}

const char *ft_piece(const FlashTokens *t,int id) {
    if (id<0 || id>=t->ordinary) return "";
    return t->pieces[id];
}

// Reka's chat separator is ordinary BPE text. Keep only a potential
// prefix between pieces, then drop the marker and any following role.
const char *ft_reka_turn(FlashTurn *turn,const char *piece) {
    const char *tag="<sep>";
    char *text=turn->text;
    // Vocabulary loading limits each decoded piece to 512 bytes.
    strcpy(text,turn->held);
    strcat(text,piece);
    turn->held[0]=0;
    char *mark=strstr(text,tag);
    if (mark) {
        *mark=0;
        turn->stop=1;
    } else {
        char *last=strrchr(text,'<');
        if (last && !strncmp(last,tag,strlen(last))) {
            strcpy(turn->held,last);
            *last=0;
        }
    }
    return text;
}

static int text(FlashTokens *t,void *match,const char *s,int *ids,int *n,int cap) {
    size_t len=strlen(s),pos=0;
    if (len>512L*(cap-*n)) return 1;
    while (pos<len) {
        if (t->match(t->pattern,s,len,pos,pos ? 0xc0000000u : 0x80000000u,match,NULL)<1) return 1;
        size_t *r=t->range(match);
        if (r[0]!=pos || r[1]<=pos || r[1]>len) return 1;
        int count=bpe_encode(t->pairs,t->bytes,s+pos,r[1]-pos,ids+*n,cap-*n);
        if (count<0) return 1;
        *n+=count;
        pos=r[1];
    }
    return 0;
}

// Literal control strings in user content are always byte-pair encoded.
int ft_messages(FlashTokens *t,const FlashMessage *messages,int count,int think,int *ids,int cap) {
    if (count<1 || cap<1) return -1;
    void *match=t->create(t->pattern,NULL);
    if (!match) return -1;
    int f=t->s->family,n=0,b=t->ordinary;
#define ID(x) do { if (n>=cap) goto fail; ids[n++]=(x); } while (0)
#define TEXT(x) do { if (text(t,match,x,ids,&n,cap)) goto fail; } while (0)
    if (f==FLASH_LLAMA3) ID(128000);
    if (f<=FLASH_V) { ID(b+2); ID(b+4); }
    if (f==FLASH_SKY && strcmp(messages[0].role,"system")) {
        ID(b+1); TEXT("system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.");
        ID(b+2); TEXT("\n");
    }
    for (int i=0;i<count;i++) {
        const char *role=messages[i].role,*body=messages[i].body;
        int system=!strcmp(role,"system") || !strcmp(role,"developer");
        int assistant=!strcmp(role,"assistant");
        if (!system && !assistant && strcmp(role,"user")) goto fail;
        if (f==FLASH_LLAMA3) {
            ID(128006); TEXT(system ? "system" : assistant ? "assistant" : "user");
            ID(128007); TEXT("\n\n"); TEXT(body); ID(128009);
        } else if (f<=FLASH_V) {
            ID(b+(system ? 6 : assistant ? 8 : 7));
            if (f==FLASH_V) TEXT("\n");
            if (assistant) { ID(b+21); ID(b+22); }
            TEXT(body);
            if (f==FLASH_V && !think && !system && !assistant) {
                size_t len=strlen(body);
                if (len<8 || strcmp(body+len-8,"/nothink")) ID(b+31);
            }
        } else if (f==FLASH_REKA) {
            // The Reka template folds the initial system message into
            // the first human turn and omits earlier reasoning spans.
            int first=!i;
            const char *prefix="";
            if (system) {
                if (i || count<2 || strcmp(messages[1].role,"user")) goto fail;
                prefix=body;
                body=messages[++i].body;
            }
            size_t len=strlen(body)+strlen(prefix);
            if (len>512L*cap) goto fail;
            char *joined=malloc(len+32);
            if (!joined) goto fail;
            snprintf(joined,len+32,"%s%s: %s%s%s <sep>",first ? "" : " ",assistant ? "assistant" : "human",
                     prefix,system ? " " : "",body);
            if (assistant) {
                char *start=strstr(joined,"<reasoning>");
                char *end=start ? strstr(start,"</reasoning>") : NULL;
                if (end) memmove(start,end+12,strlen(end+12)+1);
            }
            int bad=text(t,match,joined,ids,&n,cap);
            free(joined);
            if (bad) goto fail;
        } else {
            ID(b+1); TEXT(system ? "system\n" : assistant ? "assistant\n" : "user\n");
            TEXT(body); ID(b+2); TEXT("\n");
        }
    }
    if (f==FLASH_LLAMA3) {
        ID(128006); TEXT("assistant"); ID(128007); TEXT("\n\n");
    } else if (f<=FLASH_V) {
        ID(b+8);
        if (f==FLASH_V) {
            TEXT("\n");
            if (!think) { ID(b+21); ID(b+22); TEXT("\n"); }
        } else ID(b+(think ? 21 : 22));
    } else if (f==FLASH_REKA) TEXT(" assistant:");
    else {
        ID(b+1); TEXT("assistant\n");
        if ((f==FLASH_Q3 || !strcmp(t->s->arch,"qwen3moe") || f==FLASH_HYBRID) && !think) {
            ID(b+24); TEXT("\n\n"); ID(b+25); TEXT("\n\n");
        } else if (f==FLASH_HYBRID) { ID(b+24); TEXT("\n"); }
    }
#undef ID
#undef TEXT
    t->release(match);
    return n;
fail:
    t->release(match);
    return -1;
}

int ft_prompt(FlashTokens *t,const char *user,int think,int *ids,int cap) {
    FlashMessage msg={"user",user};
    return ft_messages(t,&msg,1,think,ids,cap);
}

int ft_raw(FlashTokens *t,const char *prompt,int *ids,int cap) {
    void *match=t->create(t->pattern,NULL);
    if (!match) return -1;
    int n=0;
    if (t->s->family==FLASH_LLAMA3 && cap>0) ids[n++]=128000;
    int bad=text(t,match,prompt,ids,&n,cap);
    t->release(match);
    return bad ? -1 : n;
}

int ft_think(const FlashTokens *t,int id) {
    int f=t->s->family;
    if (f==FLASH_REKA || f==FLASH_SKY || f==FLASH_LLAMA3) return 0;
    int first=t->ordinary+(f<=FLASH_V ? 21 : 24);
    return id==first ? 1 : id==first+1 ? -1 : 0;
}
