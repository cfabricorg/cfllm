#include "ftoken.h"
#define MASK 2097151
#include "bpe.h"
#include <dlfcn.h>

struct FlashTokens {
    const FlashShape *s;
    Pair *pairs;
    int bytes[256],ordinary;
    char **pieces,**encoded;
    int *index,start,end,chatml,chat_bos,think_tags;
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
    const char *re=t->s->family<=FLASH_REKA || t->s->family==FLASH_LLAMA3 || t->s->family==FLASH_BITNET ?
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" :
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    // Falcon-E isolates punctuation runs before case-sensitive splitting.
    if (t->s->family==FLASH_FALCON) re=
        "[\\p{P}!-/:-@\\[-`{-~]+|[^\\p{P}!-/:-@\\[-`{-~\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\p{P}!-/:-@\\[-`{-~\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\p{P}!-/:-@\\[-`{-~\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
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

static int *word_slot(char **pieces,int *table,const char *word) {
    unsigned h=0;
    for (int i=0;word[i];i++) h=h*31+(unsigned char)word[i];
    h&=MASK;
    while (table[h] && strcmp(pieces[table[h]-1],word)) h=(h+1)&MASK;
    return table+h;
}

static int *lookup(FlashTokens *t,int *table,const char *word) {
    return word_slot(t->pieces,table,word);
}

// Gemma 3 exports either scored SentencePiece BPE or explicit UTF-8 merges.
// Generate ranks for every valid split once, then use the same merge heap.
typedef struct { float score; int id; } ScoredPiece;
static int higher_score(const void *a,const void *b) {
    float x=((const ScoredPiece *)a)->score,y=((const ScoredPiece *)b)->score;
    return (x<y)-(x>y);
}

static int gemma_pairs(FlashTokens *t,ScoredPiece *order) {
    int count=0,rank=1;
    qsort(order,t->ordinary,sizeof(*order),higher_score);
    for (int j=0;j<t->ordinary;j++) {
        if (j && order[j].score!=order[j-1].score) rank=j+1;
        int id=order[j].id;
        const char *word=t->pieces[id];
        if (!word) continue;
        char left[2049];
        strcpy(left,word);
        for (int i=1;word[i];i++) {
            if ((word[i]&192)==128) continue;
            left[i]=0;
            int a=*lookup(t,t->index,left)-1;
            left[i]=word[i];
            if (a<0) continue;
            int b=*lookup(t,t->index,word+i)-1;
            if (b<0) continue;
            if (++count>MASK*3/4) return 1;
            *bpe_pair(t->pairs,a,b)=(Pair){a,b,id,rank};
        }
    }
    return !count;
}

static int gemma_vocab(FlashTokens *t,const Flash *m) {
    long off=m->info.tokens;
    const char *map=m->map;
    char word[2049];
    if (m->types>m->size-4L*t->ordinary || m->scores>m->size-4L*t->ordinary) return 1;
    for (int i=0;i<256;i++) t->bytes[i]=-1;
    for (int i=0;i<t->ordinary;i++) {
        int type;
        memcpy(&type,map+m->types+4L*i,4);
        if (read_word(m,&off,word)) return 1;
        if ((i==1 && strcmp(word,"<eos>")) || (i==2 && strcmp(word,"<bos>"))) return 1;
        if (!strcmp(word,"<start_of_turn>")) { t->start=i; continue; }
        if (!strcmp(word,"<end_of_turn>")) { t->end=i; continue; }
        unsigned byte;
        if (strlen(word)==6 && word[5]=='>' && sscanf(word,"<0x%2x>",&byte)==1 && byte<256) {
            t->bytes[byte]=i;
            continue;
        }
        if (!i || (type!=1 && type!=4) || (type==4 && word[0]=='<')) continue;
        int *slot=lookup(t,t->index,word);
        if (*slot || !(t->pieces[i]=strdup(word))) return 1;
        *slot=i+1;
    }
    if (!t->start || !t->end || (t->s->eos!=1 && t->s->eos!=t->end)) return 1;
    for (int i=0;i<256;i++) if (t->bytes[i]<0) return 1;
    if (m->scores) {
        ScoredPiece *order=malloc(t->ordinary*sizeof(*order));
        if (!order) return 1;
        for (int i=0;i<t->ordinary;i++) {
            order[i].id=i;
            memcpy(&order[i].score,map+m->scores+4L*i,4);
            if (!(order[i].score>=-1e20f && order[i].score<=1e20f)) { free(order); return 1; }
        }
        int bad=gemma_pairs(t,order);
        free(order);
        if (bad) return 1;
    } else {
        off=m->info.merges;
        for (int i=1;i<=m->info.pairs;i++) {
            if (read_word(m,&off,word)) return 1;
            char *sep=strchr(word,' ');
            if (!sep) return 1;
            *sep=0;
            int a=*lookup(t,t->index,word)-1,b=*lookup(t,t->index,sep+1)-1;
            memmove(sep,sep+1,strlen(sep+1)+1);
            int id=*lookup(t,t->index,word)-1;
            if (a<0 || b<0 || id<0) continue;
            *bpe_pair(t->pairs,a,b)=(Pair){a,b,id,i};
        }
    }
    // Keep the index in its encoded form. Only the displayed pieces change.
    t->encoded=t->pieces;
    t->pieces=calloc(t->ordinary,sizeof(char *));
    if (!t->pieces) return 1;
    for (int i=0;i<t->ordinary;i++) if (t->encoded[i]) {
        const char *p=t->encoded[i];
        char *q=t->pieces[i]=strdup(p);
        if (!q) return 1;
        while (*p) {
            if (!strncmp(p,"▁",3)) { *q++=' '; p+=3; }
            else *q++=*p++;
        }
        *q=0;
        if (q-t->pieces[i]>512) return 1;
    }
    for (int i=0;i<256;i++) {
        char bytes[2]={(char)i,0};
        if (!(t->pieces[t->bytes[i]]=strdup(bytes))) return 1;
    }
    return 0;
}

static int gemma_text(FlashTokens *t,const char *s,int *out,int cap) {
    size_t len=strlen(s);
    if (!len) return 0;
    if (cap<1 || len>512L*cap || len>16777216) return -1;
    int *symbols=malloc(len*sizeof(int)),n=0,result=-1;
    if (!symbols) return -1;
    for (size_t i=0;i<len;) {
        unsigned c=(unsigned char)s[i];
        int k=c<128 ? 1 : c<194 ? 0 : c<224 ? 2 : c<240 ? 3 : c<=244 ? 4 : 0;
        if (!k || i+k>len) goto done;
        for (int j=1;j<k;j++) if ((s[i+j]&192)!=128) goto done;
        char key[5]={0};
        memcpy(key,s+i,k);
        int id=*word_slot(t->encoded,t->index,c==' ' ? "▁" : key)-1;
        if (id>=0) symbols[n++]=id;
        else for (int j=0;j<k;j++) symbols[n++]=t->bytes[(unsigned char)s[i+j]];
        i+=k;
    }
    result=long_span(t->pairs,symbols,NULL,n,out,cap);
done:
    free(symbols);
    return result;
}

static int vocab(FlashTokens *t,const Flash *m,int *table) {
    char word[2049],joined[2049];
    long off=m->info.tokens;
    for (int i=0;i<t->s->vocab;i++) {
        if (read_word(m,&off,word)) return 1;
        if (i>=151643 && !strcmp(m->info.arch,"qwen3-dllm") &&
            ((i==151643 && strcmp(word,"<|endoftext|>")) ||
             (i==151644 && strcmp(word,"<|im_start|>")) || (i==151645 && strcmp(word,"<|im_end|>")) ||
             (i==151667 && strcmp(word,"<think>")) || (i==151668 && strcmp(word,"</think>")) ||
             (i==151669 && strcmp(word,"<|mask|>")))) return 1;
        if (t->s->family==FLASH_FALCON && i<524) {
            if ((i==11 && strcmp(word,"<|end_of_text|>")) ||
                (i==227 && strcmp(word,"<|im_start|>")) ||
                (i==228 && strcmp(word,"<|im_end|>"))) return 1;
            t->start=227; t->end=228;
            continue;
        }
        if (t->chatml && i>=t->ordinary) {
            if (!strcmp(word,"<|im_start|>")) t->start=i;
            if (!strcmp(word,"<|im_end|>")) t->end=i;
            if ((i==128000 && strcmp(word,"<|begin_of_text|>")) ||
                (i==128001 && strcmp(word,"<|end_of_text|>"))) return 1;
        }
        if ((t->s->family==FLASH_LLAMA3 || t->s->family==FLASH_BITNET) && !t->chatml &&
            ((i==128000 && strcmp(word,"<|begin_of_text|>")) || (i==128001 && strcmp(word,"<|end_of_text|>")) ||
             (i==128006 && strcmp(word,"<|start_header_id|>")) || (i==128007 && strcmp(word,"<|end_header_id|>")) ||
             (i==128009 && strcmp(word,"<|eot_id|>")))) return 1;
        if (i>=t->ordinary) continue;
        int *slot=lookup(t,table,word);
        if (*slot || !(t->pieces[i]=strdup(word))) return 1;
        *slot=i+1;
    }
    if (t->chatml && (!t->start || !t->end ||
        (t->s->family!=FLASH_FALCON && t->s->eos!=128001 && t->s->eos!=128009 && t->s->eos!=t->end))) return 1;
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
    for (int i=t->s->family==FLASH_FALCON ? 524 : 0;i<t->ordinary;i++) {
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
    // Falcon-E omits the 13 bytes that cannot occur in valid UTF-8.
    // PCRE2 validates the entire input before the first merge.
    for (int i=0;i<256;i++) {
        if (t->s->family==FLASH_FALCON && (i==192 || i==193 || i>=245)) continue;
        if (t->bytes[i]<0) return 1;
    }
    return 0;
}

void ft_close(FlashTokens *t) {
    if (!t) return;
    if (t->pieces) for (int i=0;i<t->ordinary;i++) free(t->pieces[i]);
    if (t->pattern) t->destroy(t->pattern);
    if (t->lib) dlclose(t->lib);
    if (t->encoded) for (int i=0;i<t->ordinary;i++) free(t->encoded[i]);
    free(t->encoded);
    free(t->index);
    free(t->pieces);
    free(t->pairs);
    free(t);
}

FlashTokens *ft_open(const Flash *m) {
    FlashTokens *t=calloc(1,sizeof(FlashTokens));
    if (!t) return NULL;
    t->s=m->shape;
    t->chatml=m->chatml; t->think_tags=m->think_tags; t->chat_bos=m->chat_bos;
    int f=t->s->family;
    t->ordinary=f==FLASH_LLAMA3 || f==FLASH_BITNET ? 128000 : f==FLASH_REKA ? 100256 : f==FLASH_HYBRID ? 248044 : f<=FLASH_V ? t->s->eos : 151643;
    if (f==FLASH_GEMMA3 || f==FLASH_FALCON) t->ordinary=t->s->vocab;
    int *table=calloc(MASK+1,sizeof(int));
    t->pairs=calloc(MASK+1,sizeof(Pair));
    t->pieces=calloc(t->ordinary,sizeof(char *));
    int bad=!table || !t->pairs || !t->pieces;
    if (f==FLASH_GEMMA3) {
        t->index=table;
        bad=bad || gemma_vocab(t,m);
    } else {
        bad=bad || splitter(t) || vocab(t,m,table);
        free(table);
    }
    if (bad) {
        fprintf(stderr,"Invalid Flash BPE vocabulary or PCRE2 unavailable\n");
        ft_close(t);
        return NULL;
    }
    return t;
}

int ft_reply_end(const FlashTokens *t) {
    int family=t->s->family;
    if (family==FLASH_GEMMA3 || t->chatml) return t->end;
    if (family==FLASH_BITNET || family==FLASH_LLAMA3) return 128009;
    return t->s->eos;
}

int ft_stop(const FlashTokens *t,int id) {
    if (t->s->family==FLASH_GEMMA3) return id==1 || id==t->end;
    if (id==t->s->eos) return 1;
    if (t->s->family==FLASH_BITNET) return id==128009;
    if (t->chatml) return id==128001 || id==t->end;
    if (t->s->family==FLASH_LLAMA3) return id==128001 || id==128008 || id==128009;
    if (t->s->family<=FLASH_V) return id==t->ordinary+7 || id==t->ordinary+9;
    if (t->s->family==FLASH_REKA) return 0;
    return id==t->ordinary || id==t->ordinary+2;
}

const char *ft_piece(const FlashTokens *t,int id) {
    if (id<0 || id>=t->ordinary) return "";
    return t->pieces[id] ? t->pieces[id] : "";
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

static int bpe_span(FlashTokens *t,void *match,const char *s,size_t len,int *ids,int *n,int cap) {
    size_t pos=0;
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

static int text(FlashTokens *t,void *match,const char *s,int *ids,int *n,int cap) {
    if (t->s->family==FLASH_GEMMA3) {
        int count=gemma_text(t,s,ids+*n,cap-*n);
        if (count<0) return 1;
        *n+=count;
        return 0;
    }
    return bpe_span(t,match,s,strlen(s),ids,n,cap);
}

// Literal control strings in user content are always byte-pair encoded.
int ft_messages(FlashTokens *t,const FlashMessage *messages,int count,int think,int *ids,int cap) {
    return ft_chat(t,messages,count,think,ids,cap,NULL,NULL);
}

int ft_chat(FlashTokens *t,const FlashMessage *messages,int count,int think,int *ids,int cap,int *history,int *prefix) {
    if (prefix) *prefix=0;
    int leading=1;
    if (count<1 || cap<1) return -1;
    void *match=t->create ? t->create(t->pattern,NULL) : NULL;
    if (t->create && !match) return -1;
    int f=t->s->family,n=0,b=t->ordinary;
#define ID(x) do { if (n>=cap) goto fail; ids[n++]=(x); } while (0)
#define TEXT(x) do { if (text(t,match,x,ids,&n,cap)) goto fail; } while (0)
    if (f==FLASH_GEMMA3) ID(2);
    if (f==FLASH_BITNET || (f==FLASH_LLAMA3 && t->chat_bos)) ID(128000);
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
        if (f==FLASH_GEMMA3) {
            ID(t->start); TEXT(assistant ? "model\n" : "user\n");
            while (system) {
                TEXT(body); TEXT("\n\n");
                if (++i==count) goto fail;
                role=messages[i].role; body=messages[i].body;
                system=!strcmp(role,"system") || !strcmp(role,"developer");
                if (!system && strcmp(role,"user")) goto fail;
            }
            TEXT(body); ID(t->end); TEXT("\n");
        } else if (f==FLASH_BITNET) {
            TEXT(system ? "System:" : assistant ? "Assistant:" : "User:");
            // The leading space belongs to the first BPE word.
            while (*body==' ' || *body=='\n' || *body=='\r' || *body=='\t') body++;
            size_t len=strlen(body);
            while (len && strchr(" \t\n\r",body[len-1])) len--;
            char *line=malloc(len+2);
            if (!line) goto fail;
            line[0]=' '; memcpy(line+1,body,len); line[len+1]=0;
            int bad=text(t,match,line,ids,&n,cap);
            free(line);
            if (bad) goto fail;
            ID(128009);
        } else if (t->chatml) {
            ID(t->start); TEXT(system ? "system\n" : assistant ? "assistant\n" : "user\n");
            TEXT(body); ID(t->end); TEXT("\n");
        } else if (f==FLASH_LLAMA3) {
            ID(128006); TEXT(system ? "system" : assistant ? "assistant" : "user");
            ID(128007); TEXT("\n\n"); TEXT(body); ID(128009);
        } else if (f<=FLASH_V) {
            if (system) ID(b+6);
            else if (assistant) ID(b+8);
            else ID(b+7);
            if (f==FLASH_V) TEXT("\n");
            if (assistant) {
                // Render completed turns with the model's empty reasoning
                // prefix so the next request can reuse the decoded KV.
                if (f==FLASH_V) ID(b+21);
                ID(b+22);
                const char *spaces=" \t\n\r\f\v";
                body+=strspn(body,spaces);
                size_t len=strlen(body);
                while (len && strchr(spaces,body[len-1])) len--;
                if (f==FLASH_V && len) TEXT("\n");
                if (bpe_span(t,match,body,len,ids,&n,cap)) goto fail;
            } else TEXT(body);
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
            // The first user header is identical across independent
            // requests. Stop before the first byte of user content.
            if (prefix && leading && !system && !assistant && f==FLASH_HYBRID) *prefix=n;
            if (!system) leading=0;
            TEXT(body); ID(b+2); TEXT("\n");
        }
    }
    if (f==FLASH_GEMMA3) {
        ID(t->start); TEXT("model\n");
    } else if (f==FLASH_BITNET) {
        TEXT("Assistant: ");
    } else if (t->chatml) {
        ID(t->start); TEXT("assistant\n");
    } else if (f==FLASH_LLAMA3) {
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
        // The next turn renders the assistant's answer without this
        // generation-only thinking preamble. Its length depends on BPE.
        if (history && f==FLASH_HYBRID) *history=n;
        if (t->think_tags && !think) {
            ID(b+24); TEXT("\n\n"); ID(b+25); TEXT("\n\n");
        } else if (f==FLASH_HYBRID) { ID(b+24); TEXT("\n"); }
    }
#undef ID
#undef TEXT
    if (match) t->release(match);
    return n;
fail:
    if (match) t->release(match);
    return -1;
}

int ft_prompt(FlashTokens *t,const char *user,int think,int *ids,int cap) {
    FlashMessage msg={"user",user};
    return ft_messages(t,&msg,1,think,ids,cap);
}

// An assistant continuation starts inside an existing conversation.
int ft_continuation(FlashTokens *t,const char *prompt,int *ids,int cap) {
    if (t->s->family==FLASH_GEMMA3) return gemma_text(t,prompt,ids,cap);
    void *match=t->create(t->pattern,NULL);
    if (!match) return -1;
    int n=0;
    int bad=text(t,match,prompt,ids,&n,cap);
    if (match) t->release(match);
    return bad ? -1 : n;
}

int ft_raw(FlashTokens *t,const char *prompt,int *ids,int cap) {
    int bos=t->s->family==FLASH_GEMMA3 ? 2 : (t->s->family==FLASH_LLAMA3 || t->s->family==FLASH_BITNET) ? 128000 : 0;
    if (bos && cap<1) return -1;
    if (bos) *ids++=bos;
    int n=ft_continuation(t,prompt,ids,cap-(bos!=0));
    return n<0 ? -1 : n+(bos!=0);
}

int ft_think(const FlashTokens *t,int id) {
    int f=t->s->family;
    if (f==FLASH_BITNET || f==FLASH_FALCON || f==FLASH_REKA || f==FLASH_SKY || f==FLASH_LLAMA3 || f==FLASH_GEMMA3) return 0;
    int first=t->ordinary+(f<=FLASH_V ? 21 : 24);
    return id==first ? 1 : id==first+1 ? -1 : 0;
}
