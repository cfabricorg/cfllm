// Request-local incremental JSON recognizer. Test an entire token on a
// copy of the active stack, then commit only the sampled token.
#include "guide.h"
#include "models/qtopk.h"
#include "json.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

const unsigned char *output_allowed;

enum { OBJECT=1, ARRAY=2, STRING=4, INTEGER=8, NUMBER=16, BOOLEAN=32, NIL=64, ANY=127 };
enum { DEPTH=32, OPTIONS=64 };
typedef struct Rule Rule;
struct Rule {
    int type, count, closed, single;
    int min_items, max_items, bounded;
    uint64_t required;
    Rule *items, *next;
    char *key[OPTIONS];
    Rule *child[OPTIONS];
};
static Rule any={.type=ANY}, object={.type=OBJECT}, string_rule={.type=STRING};
typedef struct {
    Rule *rule;
    uint64_t used;
    int array, elements;
} Frame;
enum { VALUE, KEY, COLON, AFTER, ELEMENT, TEXT, MATCH, DIGITS, DONE };
typedef struct {
    Frame stack[DEPTH];
    Rule *rule;
    int depth, mode, offset, escape, utf, lo, hi, number, space, hex, surrogate;
    uint64_t options;
    const char *literal;
} Cursor;
struct Guide {
    Rule *rules;
    Cursor cursor;
    char *data;
    size_t length, capacity;
    int tools, answer, automatic;
    int labels,missing;
    float softcap;
    float *logits;
};

Guide *guide_decision(int count,float *logits,float softcap) {
    if (count<2 || count>26 || !logits) return NULL;
    Guide *g=calloc(1,sizeof(Guide));
    if (g) {
        g->labels=count;
        g->softcap=softcap;
        g->logits=logits;
    }
    return g;
}

int guide_missing_label(const Guide *g) { return g && g->missing; }

// PieceAt resolves compact vocabulary rows and excludes control tokens.
// Distinct single tokens such as "A" and " A" represent the same answer.
static int decision_row(Guide *g,const float *scores,int rows,PieceAt piece,void *model) {
    if (!piece || guide_done(g)) return -1;
    int ids[26];
    for (int i=0;i<g->labels;i++) ids[i]=-1;
    for (int r=0;r<rows;r++) {
        if ((output_allowed && !output_allowed[r]) || scores[r]==-INFINITY) continue;
        size_t len=0;
        const char *s=piece(model,r,&len);
        if (!s) continue;
        if (len==2 && s[0]==' ') { s++; len--; }
        if (len!=1 || *s<'A' || *s>='A'+g->labels) continue;
        if (!isfinite(scores[r])) return -1;
        float value=g->softcap ? g->softcap*tanhf(scores[r]/g->softcap) : scores[r];
        int i=*s-'A';
        if (ids[i]<0) {
            ids[i]=r;
            g->logits[i]=value;
        } else {
            float a=g->logits[i],b=value;
            g->logits[i]=fmaxf(a,b)+log1pf(expf(-fabsf(a-b)));
            if (scores[r]>scores[ids[i]]) ids[i]=r;
        }
    }
    int best=0;
    for (int i=0;i<g->labels;i++) {
        if (ids[i]<0) { g->missing=1; return -1; }
        if (g->logits[i]>g->logits[best]) best=i;
    }
    g->cursor.mode=DONE;
    return ids[best];
}

void guide_free(Guide *g) {
    if (!g) return;
    while (g->rules) {
        Rule *r=g->rules;
        g->rules=r->next;
        for (int i=0;i<r->count;i++) free(r->key[i]);
        free(r);
    }
    free(g->data);
    free(g);
}

static Rule *new_rule(Guide *g,int type) {
    Rule *r=calloc(1,sizeof(Rule));
    if (r) { r->next=g->rules; g->rules=r; r->type=type; }
    return r;
}

static int eq(Json *j,size_t i,const char *s) {
    char *v=json_string(j,i);
    int ok=v && !strcmp(v,s);
    free(v);
    return ok;
}

static char *raw(Json *j,size_t i) {
    JsonToken t=j->tokens[i];
    return strndup(j->text+t.start,t.end-t.start);
}

static int kind(Json *j,size_t i) {
    const char *names[]={"object","array","string","integer","number","boolean","null"};
    for (int k=0;k<7;k++) if (eq(j,i,names[k])) return 1<<k;
    return 0;
}

static int add(Rule *r,char *key,Rule *child) {
    if (!key || r->count==OPTIONS) { free(key); return 0; }
    for (int i=0;i<r->count;i++) if (!strcmp(key,r->key[i])) { free(key); return 0; }
    r->key[r->count]=key;
    r->child[r->count++]=child;
    return 1;
}

static int item_bound(Json *j,size_t i,int *value) {
    if (!i) return 1;
    const char *p=j->text+j->tokens[i].start;
    char *end;
    long n=strtol(p,&end,10);
    if (p==end || end!=j->text+j->tokens[i].end || n<0 || n>2147483647) return 0;
    *value=n;
    return 1;
}

// Declared properties form a closed set. An untyped object without
// properties stays open unless additionalProperties is explicitly false.
static Rule *compile(Guide *g,Json *j,size_t schema,int depth,int strict) {
    if (!json_is(j,schema,'{') || depth>=DEPTH-2) return NULL;
    size_t t=json_get(j,schema,"type"), props=json_get(j,schema,"properties");
    size_t req=json_get(j,schema,"required"), items=json_get(j,schema,"items");
    size_t values=json_get(j,schema,"enum"), one=json_get(j,schema,"const");
    size_t extra=json_get(j,schema,"additionalProperties");
    int type=t ? kind(j,t) : props ? OBJECT : items ? ARRAY : ANY;
    if (json_is(j,t,'[')) for (size_t i=json_first(j,t);i;i=json_next(j,t,i)) {
        int k=kind(j,i);
        if (!k) return NULL;
        type|=k;
    }
    if (!type || (props && !json_is(j,props,'{')) || (req && !json_is(j,req,'[')) ||
        (extra && !json_is(j,extra,'f') && !json_is(j,extra,'t'))) return NULL;
    if (strict) for (size_t i=schema+1;i<j->tokens[schema].next;i=j->tokens[i+1].next) {
        const char *keys[]={"type","properties","required","items","additionalProperties","enum",
            "const","description","title","default","examples","$schema","$id","$comment","minItems","maxItems",NULL};
        int k=0;
        while (keys[k] && !eq(j,i,keys[k])) k++;
        if (!keys[k]) return NULL;
    }
    Rule *r=new_rule(g,type);
    if (!r) return NULL;
    size_t max=json_get(j,schema,"maxItems");
    r->bounded=max!=0;
    if (!item_bound(j,json_get(j,schema,"minItems"),&r->min_items) ||
        !item_bound(j,max,&r->max_items) || (max && r->min_items>r->max_items)) return NULL;
    if (values || one) {
        if ((values && one) || props || items || req) return NULL;
        for (size_t i=one ? one : json_first(j,values);i;i=one ? 0 : json_next(j,values,i)) {
            int k=json_is(j,i,'"') ? STRING : json_is(j,i,'n') ? NIL :
                json_is(j,i,'t') || json_is(j,i,'f') ? BOOLEAN : NUMBER|INTEGER;
            if (!(k&type) || json_is(j,i,'{') || json_is(j,i,'[') || !add(r,raw(j,i),NULL)) return NULL;
            if ((k&NUMBER) && !(type&NUMBER) && strpbrk(r->key[r->count-1],".eE")) return NULL;
        }
        return r->count ? r : NULL;
    }
    if (items && !(r->items=compile(g,j,items,depth+1,strict))) return NULL;
    r->closed=json_is(j,extra,'f');
    if (props) for (size_t i=props+1;i<j->tokens[props].next;i=j->tokens[i+1].next) {
        Rule *child=compile(g,j,i+1,depth+1,strict);
        if (!child || !add(r,raw(j,i),child)) return NULL;
        r->closed=1;
    }
    for (size_t i=json_first(j,req);i;i=json_next(j,req,i)) {
        int k=0;
        char *name=raw(j,i);
        if (!name) return NULL;
        while (k<r->count && strcmp(name,r->key[k])) k++;
        free(name);
        if (k==r->count) return NULL;
        r->required|=1ULL<<k;
    }
    return r;
}

static uint64_t mask(Rule *r) {
    return r->count==64 ? UINT64_MAX : (1ULL<<r->count)-1;
}

static void finish(Cursor *c) {
    c->mode=c->depth ? AFTER : DONE;
}

static int digit(int ch) { return ch>='0' && ch<='9'; }

// Number states: sign, zero, integer, decimal point, fraction, exponent,
// exponent sign, exponent digits. Delimiters belong to the parent.
static int numeric(Cursor *c,int ch) {
    int n=c->number;
    if (digit(ch)) {
        if (n==2) return 0;
        c->number=n>=6 ? 8 : n>=4 ? 5 : n==1 && ch=='0' ? 2 : 3;
    } else if (n==6 && (ch=='+' || ch=='-')) c->number=7;
    else if ((n==2 || n==3) && ch=='.' && (c->rule->type&NUMBER)) c->number=4;
    else if ((n==2 || n==3 || n==5) && (ch=='e'||ch=='E') && (c->rule->type&NUMBER)) c->number=6;
    else return (n==2 || n==3 || n==5 || n==8) ? -1 : 0;
    return 1;
}

static int text_byte(Cursor *c,int ch) {
    if (c->utf) {
        if (ch<c->lo || ch>c->hi) return 0;
        c->utf--; c->lo=128; c->hi=191;
    } else if (c->escape>1) {
        if (!digit(ch) && !(ch>='a' && ch<='f') && !(ch>='A' && ch<='F')) return 0;
        c->hex=c->hex*16+(digit(ch) ? ch-'0' : (ch|32)-'a'+10);
        if (c->escape==4) {
            int low=c->hex>=0xdc && c->hex<=0xdf;
            if (low!=c->surrogate) return 0;
        }
        if (--c->escape==1) {
            c->escape=0;
            c->surrogate=c->hex>=0xd800 && c->hex<=0xdbff;
        }
    } else if (c->escape) {
        if (!strchr("\"\\/bfnrtu",ch)) return 0;
        if (c->surrogate && ch!='u') return 0;
        c->hex=0;
        c->escape=ch=='u' ? 5 : 0;
    } else if (ch=='\\') c->escape=1;
    else if (c->surrogate) return 0;
    else if (ch=='"') {
        if (c->offset) { c->mode=COLON; c->rule=&any; }
        else finish(c);
    } else if (ch<32) return 0;
    else if (ch>=128) {
        if (ch<194 || ch>244) return 0;
        c->utf=ch<224 ? 1 : ch<240 ? 2 : 3;
        c->lo=ch==224 ? 160 : ch==240 ? 144 : 128;
        c->hi=ch==237 ? 159 : ch==244 ? 143 : 191;
    }
    return 1;
}

static int advance(Cursor *c,int ch) {
    if (!ch) return 0;
    Frame *f=c->depth ? &c->stack[c->depth-1] : NULL;
    if (c->mode==TEXT) return text_byte(c,ch);
    if (c->mode==DIGITS) {
        int n=numeric(c,ch);
        if (n>=0) return n;
        finish(c);
    }
    if (c->mode!=MATCH && strchr(" \r\n\t",ch)) return ++c->space<=2;
    c->space=0;
    if (c->mode==AFTER) {
        Rule *r=f->rule;
        if (ch==',') {
            if (r->single || (!f->array && r->closed && f->used==mask(r))) return 0;
            if (f->array) {
                if (r->bounded && f->elements>=r->max_items) return 0;
                f->elements++;
                c->mode=VALUE; c->rule=r->items ? r->items : &any;
            }
            else c->mode=KEY;
            return 1;
        }
        if (ch!=(f->array ? ']' : '}') ||
            (f->array ? f->elements<r->min_items : (r->required&~f->used)!=0)) return 0;
        c->depth--; finish(c);
        return 1;
    }
    if (c->mode==COLON) { c->mode=VALUE; return ch==':'; }
    if (c->mode==ELEMENT) {
        if (ch==']') {
            if (f->rule->min_items) return 0;
            c->depth--; finish(c); return 1;
        }
        if (f->rule->bounded && !f->rule->max_items) return 0;
        f->elements=1;
        c->mode=VALUE;
        c->rule=f->rule->items ? f->rule->items : &any;
    }
    if (c->mode==KEY) {
        Rule *r=f->rule;
        if (ch=='}' && !r->single && !f->used && !r->required) { c->depth--; finish(c); return 1; }
        if (ch!='"') return 0;
        if (!r->closed) { c->mode=TEXT; c->offset=1; f->used=1; return 1; }
        c->rule=r; c->options=mask(r)&~f->used; c->offset=0; c->literal=NULL; c->mode=MATCH;
    }
    Rule *r=c->rule;
    if (c->mode==VALUE) {
        if (r->count && !r->child[0]) {
            c->options=mask(r); c->offset=0; c->literal=NULL; c->mode=MATCH;
        } else if (ch=='{' || ch=='[') {
            int type=ch=='{' ? OBJECT : ARRAY;
            if (!(r->type&type) || c->depth>=DEPTH) return 0;
            c->stack[c->depth].array=type==ARRAY;
            c->stack[c->depth].rule=r;
            c->stack[c->depth++].used=0;
            c->mode=type==OBJECT ? KEY : ELEMENT;
            return 1;
        } else if (ch=='"') { c->mode=TEXT; c->offset=0; return r->type&STRING; }
        else if (digit(ch) || ch=='-') {
            c->mode=DIGITS; c->number=1;
            return (r->type&(NUMBER|INTEGER)) && (ch=='-' || numeric(c,ch));
        } else {
            if (ch=='n' && (r->type&NIL)) c->literal="null";
            else if ((ch=='t'||ch=='f') && (r->type&BOOLEAN)) c->literal=ch=='t' ? "true" : "false";
            else return 0;
            c->mode=MATCH; c->offset=0;
        }
    }
    if (c->mode!=MATCH) return 0;
    if (c->literal) {
        if (c->literal[c->offset++]!=ch) return 0;
        if (!c->literal[c->offset]) finish(c);
        return 1;
    }
    // A numeric enum may have both a value and its extension (1 and 10).
    // Only commit the shorter value when its delimiter arrives.
    int matched=0;
    for (int k=0;k<r->count;k++) if (c->options&(1ULL<<k)) {
        const unsigned char *p=(const unsigned char *)r->key[k]+c->offset;
        if (!*p && !r->child[k]) matched=1;
        if (*p!=ch) c->options&=~(1ULL<<k);
        else if (!p[1] && !digit(ch)) {
            if (r->child[k]) {
                f->used|=1ULL<<k;
                c->rule=r->child[k]; c->mode=COLON;
            } else finish(c);
            return 1;
        }
    }
    if (matched && !c->options) {
        finish(c);
        return advance(c,ch);
    }
    c->offset++;
    return c->options!=0;
}

static int consume(Cursor *c,const char *p,size_t n) {
    if (!p || !n) return 0;
    for (size_t i=0;i<n;i++) if (!advance(c,(unsigned char)p[i])) return 0;
    return 1;
}

static Rule *parameters(Guide *g,Json *j,size_t params,int strict) {
    Rule *args=params ? compile(g,j,params,1,strict) : new_rule(g,OBJECT);
    if (args && args->type==ANY) args->type=OBJECT;
    if (args && !params) args->closed=1;
    if (!args || args->type!=OBJECT || (args->count && !args->child[0])) return NULL;
    return args;
}

Guide *guide_parameters(const char *schema) {
    Json j={0};
    if (schema && !json_parse(&j,schema)) return NULL;
    Guide *g=calloc(1,sizeof(Guide));
    if (g && !(g->cursor.rule=parameters(g,&j,schema ? 1 : 0,1))) {
        guide_free(g);
        g=NULL;
    }
    json_free(&j);
    return g;
}

int guide_accepts(const Guide *g,const char *object) {
    if (!g || !object) return 0;
    Cursor c=g->cursor;
    return consume(&c,object,strlen(object)) && c.mode==DONE;
}

// Some native templates emit one extra JSON string around a structured
// value, or a trailing comma. Repair only complete delimited values.
// The caller owns *text and must still check the decoded schema.
int guide_parse_args(Json *j,char **text,int unwrap) {
    for (int pass=0;pass<=unwrap;pass++) {
        char *s=*text;
        if (!s) return 0;
        int quote=0,escape=0;
        char prev=0;
        for (size_t i=0;s[i];i++) {
            char ch=s[i];
            if (quote) {
                if (escape) escape=0;
                else if (ch=='\\') escape=1;
                else if (ch=='"') { quote=0; prev=ch; }
            } else if (ch=='"') quote=1;
            else if (!strchr(" \n\t\r",ch)) {
                if (ch==',' && prev && !strchr("[{,:",prev)) {
                    char next=s[i+1+strspn(s+i+1," \n\t\r")];
                    if (next=='}' || next==']') s[i]=' ';
                }
                prev=ch;
            }
        }
        if (!json_parse(j,s)) { json_free(j); return 0; }
        if (pass==unwrap || !json_is(j,1,'"')) return 1;
        *text=json_string(j,1);
        json_free(j);
        free(s);
    }
    return 0;
}

int guide_accepts_tool(Json *j,size_t function,const char *object) {
    Guide *g=calloc(1,sizeof(Guide));
    if (!g) return 0;
    size_t schema=json_get(j,function,"parameters");
    int strict=json_is(j,json_get(j,function,"strict"),'t');
    Rule *r=parameters(g,j,schema,strict);
    g->cursor.rule=r;
    // Non-strict native tools may carry extra keys. Keep the declared
    // types and required mask, and track extras for duplicate detection.
    if (r && schema && !strict && !json_is(j,json_get(j,schema,"additionalProperties"),'f')) {
        Json args={0};
        if (!json_parse(&args,object) || !json_is(&args,1,'{')) r=NULL;
        if (r) r->closed=1;
        for (size_t i=2;r && i<args.tokens[1].next;i=args.tokens[i+1].next) {
            char *key=raw(&args,i);
            if (!key) { r=NULL; break; }
            int k=0;
            while (k<r->count && strcmp(r->key[k],key)) k++;
            if (k<r->count) free(key);
            else if (!add(r,key,&any)) r=NULL;
        }
        json_free(&args);
    }
    int ok=r && guide_accepts(g,object);
    guide_free(g);
    return ok;
}

int guide_auto_tools(const Guide *g) { return g && g->automatic; }

int guide_done(const Guide *g) { return g && g->cursor.mode==DONE; }

int guide_feed(Guide *g,const char *p,size_t n) {
    Cursor next=g->cursor;
    if (!consume(&next,p,n)) return 0;
    if (g->length+n+1>g->capacity) {
        size_t cap=2*(g->length+n+1);
        char *data=realloc(g->data,cap);
        if (!data) return 0;
        g->data=data; g->capacity=cap;
    }
    memcpy(g->data+g->length,p,n);
    g->length+=n;
    g->data[g->length]=0;
    g->cursor=next;
    return 1;
}

// Filter before top-k and nucleus truncation. For greedy requests only
// test rows that can improve on the best admissible score seen so far.
int sample_row(const Sampling *s,unsigned *rng,const float *scores,int rows,PieceAt piece,void *model) {
    Guide *g=s->guide;
    if (g && g->labels) return decision_row(g,scores,rows,piece,model);
    int greedy=!s->temperature || s->top_k==1;
    int k=s->top_k && s->top_k<rows ? s->top_k : rows;
    Choice local[512];
    unsigned char leading[256]={0};
    Choice *choices=greedy || k<=512 ? local : malloc(k*sizeof(Choice));
    if (!choices) return -1;
    int best=-1,n=0;
    if (!g && !greedy && !output_allowed) {
        top_choices(choices,scores,rows,k);
        n=k;
        while (n && choices[n-1].score==-INFINITY) n--;
    } else for (int i=0;i<rows;i++) {
        if (output_allowed && !output_allowed[i]) continue;
        if (!isfinite(scores[i]) || (greedy && best>=0 && scores[i]<=scores[best])) continue;
        // Later IDs cannot win a tie with an existing heap entry.
        if (!greedy && n==k && scores[i]<=choices[0].score) continue;
        if (g) {
            size_t len=0;
            const char *p=piece(model,i,&len);
            if (!p || !len) continue;
            // Many pieces share an impossible first byte at punctuation,
            // function names and enums. Reject them before copying the stack.
            unsigned byte=(unsigned char)p[0];
            if (leading[byte]==1) continue;
            Cursor trial=g->cursor;
            if (!advance(&trial,byte)) { leading[byte]=1; continue; }
            if (len>1 && !consume(&trial,p+1,len-1)) continue;
        }
        if (greedy) best=i;
        else if (n<k) {
            choices[n++]=(Choice){scores[i],i,0};
            if (n==k && k<rows) for (int j=k/2;j>0;j--) sift(choices,k,j-1);
        } else {
            choices[0]=(Choice){scores[i],i,0};
            sift(choices,k,0);
        }
    }
    if (n) {
        if (g || output_allowed) qsort(choices,n,sizeof(Choice),descending);
        if (s->top_k && n>s->top_k) n=s->top_k;
        double total=0;
        for (int i=0;i<n;i++) {
            total+=exp((choices[i].score-choices[0].score)/s->temperature);
            choices[i].mass=total;
        }
        while (n>1 && choices[n-2].mass>=s->top_p*total) n--;
        *rng=*rng*1664525u+1013904223u;
        double draw=*rng/4294967296.0*choices[n-1].mass;
        int i=0;
        while (i+1<n && choices[i].mass<=draw) i++;
        best=choices[i].id;
    }
    if (choices!=local) free(choices);
    if (g && best>=0) {
        size_t len=0;
        const char *p=piece(model,best,&len);
        if (!guide_feed(g,p,len)) return -1;
    }
    return best;
}

static char *message_text(Json *j,size_t msg) {
    size_t role=json_get(j,msg,"role"), content=json_get(j,msg,"content");
    size_t calls=json_get(j,msg,"tool_calls");
    int tool=eq(j,role,"tool"), assistant=eq(j,role,"assistant");
    if (!tool && !assistant && !eq(j,role,"user") && !eq(j,role,"system") && !eq(j,role,"developer")) return NULL;
    if (calls && (!assistant || !json_is(j,calls,'['))) return NULL;
    char *text=NULL;
    size_t length;
    FILE *f=open_memstream(&text,&length);
    if (!f) return NULL;
    int bad=0;
    if (tool) {
        fputs("Tool result for ",f);
        size_t id=json_get(j,msg,"tool_call_id");
        if (!json_is(j,id,'"')) bad=1;
        else json_raw(f,j,id);
        fputs(": ",f);
    }
    if (json_is(j,content,'[')) {
        for (size_t i=json_first(j,content);i;i=json_next(j,content,i)) {
            char *part=json_string(j,json_get(j,i,"text"));
            if (!part || !eq(j,json_get(j,i,"type"),"text")) bad=1;
            else fputs(part,f);
            free(part);
        }
    } else {
        char *part=json_string(j,content);
        if (part) fputs(part,f);
        else if (!json_first(j,calls)) bad=1;
        free(part);
    }
    if (json_first(j,calls)) { fputs("\nTool calls: ",f); json_raw(f,j,calls); }
    if (fclose(f) || bad) { free(text); return NULL; }
    return text;
}

// Preserve message boundaries for chat models. Stories accepts only a
// single prompt, so flatten its short transcript before tokenization.
static char *rewrite(Json *j,const char *instruction,int stories,int guided) {
    char *body=NULL,*flat=NULL;
    size_t size,len;
    FILE *out=open_memstream(&body,&size);
    if (!out) return NULL;
    FILE *f=stories ? open_memstream(&flat,&len) : out;
    if (!f) { fclose(out); free(body); return NULL; }
    fputs("{",out);
    for (size_t i=2;i<j->tokens[1].next;i=j->tokens[i+1].next) {
        if (eq(j,i,"messages") || eq(j,i,"tools") || eq(j,i,"tool_choice") ||
            (guided && (eq(j,i,"reasoning_effort") || eq(j,i,"enable_thinking") ||
             eq(j,i,"chat_template_kwargs") || eq(j,i,"max_reasoning_tokens")))) continue;
        json_raw(out,j,i); fputc(':',out); json_raw(out,j,i+1); fputc(',',out);
    }
    fputs("\"messages\":[",out);
    if (instruction && !stories) {
        fputs("{\"role\":\"system\",\"content\":",out);
        json_quote(out,instruction); fputs("},",out);
    } else if (instruction) fprintf(f,"%s\n",instruction);
    size_t messages=json_get(j,1,"messages");
    int bad=0, included=0;
    for (size_t i=json_first(j,messages);i;i=json_next(j,messages,i)) {
        size_t role=json_get(j,i,"role");
        size_t calls=json_get(j,i,"tool_calls");
        if (eq(j,role,"assistant") && json_is(j,json_get(j,i,"content"),'n') &&
            (!calls || (json_is(j,calls,'[') && !json_first(j,calls)))) continue;
        char *text=message_text(j,i);
        if (!text) { bad=1; break; }
        if (stories) { json_raw(f,j,role); fprintf(f,": %s\n",text); }
        else {
            if (included) fputc(',',out);
            fputs("{\"role\":",out);
            if (eq(j,role,"tool")) fputs("\"user\"",out);
            else json_raw(out,j,role);
            fputs(",\"content\":",out); json_quote(out,text); fputc('}',out);
        }
        included++;
        free(text);
    }
    if (stories) {
        if (fclose(f)) bad=1;
        fputs("{\"role\":\"user\",\"content\":",out);
        if (flat) {
            for (char *p=flat;*p;p++) if ((unsigned char)*p<32) *p=' ';
            json_quote(out,flat);
        }
        free(flat); fputc('}',out);
    }
    fputs("]}",out);
    if (fclose(out) || bad || !included) { free(body); return NULL; }
    return body;
}

// Qwen templates associate observations by position. Accept results in
// completion order on the wire and render them in the original call order.
static int order_results(Json *j,char **body) {
    size_t messages=json_get(j,1,"messages");
    char *updated=NULL;
    size_t length=0,from=0;
    FILE *f=NULL;
    for (size_t m=json_first(j,messages);m;m=json_next(j,messages,m)) {
        size_t calls=json_get(j,m,"tool_calls");
        if (eq(j,json_get(j,m,"role"),"tool") || json_get(j,m,"tool_call_id")) goto bad;
        if (!calls) continue;
        if (!eq(j,json_get(j,m,"role"),"assistant") || !json_is(j,calls,'[')) goto bad;
        size_t ids[OPTIONS],results[OPTIONS]={0};
        int n=0;
        for (size_t c=json_first(j,calls);c;c=json_next(j,calls,c)) {
            size_t id=json_get(j,c,"id"),fn=json_get(j,c,"function"),name=json_get(j,fn,"name");
            size_t args=json_get(j,fn,"arguments"),type=json_get(j,c,"type");
            if (n==OPTIONS || !json_is(j,id,'"') || eq(j,id,"") ||
                !json_is(j,name,'"') || eq(j,name,"") || (type && !eq(j,type,"function"))) goto bad;
            if (!json_is(j,args,'{')) {
                char *s=json_string(j,args);
                Json parsed={0};
                int ok=s && json_parse(&parsed,s) && json_is(&parsed,1,'{');
                json_free(&parsed);
                if (!ok) {
                    // Repair only the inner argument string, then give
                    // native templates and guided history the same JSON.
                    ok=guide_parse_args(&parsed,&s,1) && json_is(&parsed,1,'{');
                    json_free(&parsed);
                    if (!ok || (!f && !(f=open_memstream(&updated,&length)))) {
                        free(s);
                        goto bad;
                    }
                    fwrite(*body+from,1,j->tokens[args].start-from,f);
                    json_quote(f,s);
                    from=j->tokens[args].end;
                }
                free(s);
            }
            ids[n++]=id;
        }
        size_t first=json_next(j,messages,m);
        int reorder=0;
        for (int i=0;i<n;i++) {
            m=json_next(j,messages,m);
            if (!m || !eq(j,json_get(j,m,"role"),"tool") || json_get(j,m,"tool_calls")) goto bad;
            char *id=json_string(j,json_get(j,m,"tool_call_id"));
            if (!id) goto bad;
            int k=0;
            while (k<n && !eq(j,ids[k],id)) k++;
            free(id);
            if (k==n || results[k]) goto bad;
            results[k]=m;
            if (i!=k) reorder=1;
        }
        if (!reorder) continue;
        if (!f && !(f=open_memstream(&updated,&length))) goto bad;
        fwrite(*body+from,1,j->tokens[first].start-from,f);
        for (int i=0;i<n;i++) {
            if (i) fputc(',',f);
            json_raw(f,j,results[i]);
        }
        from=j->tokens[m].end;
    }
    if (f) {
        fputs(*body+from,f);
        if (fclose(f)) { free(updated); return 0; }
        json_free(j);
        free(*body);
        *body=updated;
        return json_parse(j,updated);
    }
    return 1;
bad:
    if (f) fclose(f);
    free(updated);
    return 0;
}

static const char *prepare(Guide *g,Json *j,char **body,int stories,int qwen) {
    if (qwen==GUIDE_QWEN4_NO_TOOLS) {
        const char *disabled="Tools are disabled for this profile";
        if (json_first(j,json_get(j,1,"tools"))) return disabled;
        size_t msgs=json_get(j,1,"messages");
        for (size_t i=json_first(j,msgs);i;i=json_next(j,msgs,i)) {
            if (eq(j,json_get(j,i,"role"),"tool") || json_get(j,i,"tool_call_id") ||
                json_first(j,json_get(j,i,"tool_calls"))) return disabled;
        }
        qwen=GUIDE_QWEN4;
    }
    size_t parallel=json_get(j,1,"parallel_tool_calls");
    if (parallel && !json_is(j,parallel,'t') && !json_is(j,parallel,'f'))
        return "Expected a boolean parallel_tool_calls";
    if (!order_results(j,body)) return "Expected one matching tool result per function call (up to 64 per turn)";
    size_t tools=json_get(j,1,"tools"), choice=json_get(j,1,"tool_choice");
    size_t format=json_get(j,1,"response_format"), type=json_get(j,format,"type");
    size_t schema=json_get(j,json_get(j,format,"json_schema"),"schema");
    if (tools && !json_is(j,tools,'[')) return "Expected an array of function tools";
    int automatic=!choice || eq(j,choice,"auto"), none=eq(j,choice,"none");
    size_t named=json_get(j,json_get(j,choice,"function"),"name");
    if (!automatic && !none && !eq(j,choice,"required") &&
        !(json_is(j,named,'"') && eq(j,json_get(j,choice,"type"),"function"))) return "Invalid tool_choice";
    int use=json_first(j,tools) && !none;
    int batch=json_is(j,parallel,'t');
    if (!use && !automatic && !none) return "tool_choice requires a declared function";
    Rule *answer=NULL;
    if (format && !eq(j,type,"text")) {
        if (eq(j,type,"json_object")) answer=&object;
        else if (eq(j,type,"json_schema")) answer=compile(g,j,schema,0,1);
        if (!answer || answer->type!=OBJECT || (answer->count && !answer->child[0])) return "Expected a supported object response_format schema";
    }
    // Qwen3 and Qwen4 have different native control tokens and call bodies.
    // Named, required and strict requests always use the schema filter.
    int native=!answer && ((qwen==GUIDE_QWEN4 && (automatic || none)) ||
                           (qwen==GUIDE_QWEN3 && automatic && use));
    if (native) for (size_t i=json_first(j,tools);i;i=json_next(j,tools,i))
        if (json_is(j,json_get(j,json_get(j,i,"function"),"strict"),'t')) native=0;
    if (native && qwen==GUIDE_QWEN4) return NULL;
    Rule *root=answer;
    if (use) {
        root=new_rule(g,OBJECT);
        if (!root) return "Cannot allocate tool schema";
        root->closed=root->single=1;
        g->tools=1;
        g->automatic=automatic;
        for (size_t i=json_first(j,tools);i;i=json_next(j,tools,i)) {
            size_t fn=json_get(j,i,"function"), name=json_get(j,fn,"name");
            size_t params=json_get(j,fn,"parameters");
            char *s=json_string(j,name);
            int valid=s && *s && strlen(s)<=128 && !strpbrk(s," \r\n\t\"\\") && strcmp(s,"$answer") && strcmp(s,"$calls");
            int selected=!named || (valid && eq(j,named,s));
            free(s);
            if (!valid || !eq(j,json_get(j,i,"type"),"function")) return "Invalid function name or type";
            if (!selected) continue;
            Rule *args=parameters(g,j,params,json_is(j,json_get(j,fn,"strict"),'t'));
            if (!args || !add(root,raw(j,name),args))
                return "Unsupported function parameters, duplicate name or too many tools";
        }
        if (!root->count) return "Unknown function in tool_choice";
        if (native) return NULL; // The declared tools have passed validation.
        if (batch) {
            // Keep the item rule separate so neither nested batches nor
            // final answers can appear inside a list of function calls.
            Rule *items=root,*list=new_rule(g,ARRAY);
            root=new_rule(g,OBJECT);
            if (!list || !root) return "Cannot allocate parallel tool schema";
            list->items=items;
            list->min_items=1;
            list->bounded=1;
            list->max_items=OPTIONS;
            root->closed=root->single=1;
            if (!add(root,strdup("\"$calls\""),list)) return "Cannot allocate call list";
            for (int k=0;k<items->count;k++)
                if (!add(root,strdup(items->key[k]),items->child[k])) return "Too many parallel tools";
        }
        if (automatic && !add(root,strdup("\"$answer\""),answer ? answer : &string_rule)) return "Too many tools";
        g->answer=answer!=NULL;
    }
    g->cursor.rule=root;
    char *instruction=NULL;
    if (root) {
        size_t n;
        FILE *f=open_memstream(&instruction,&n);
        if (!f) return "Cannot allocate instructions";
        if (use) {
            fputs("Respond with one JSON object. To call a tool use {\"FUNCTION_NAME\":{...arguments...}}. ",f);
            if (batch) fputs("For independent calls use {\"$calls\":[{\"FUNCTION_NAME\":{...}},{\"FUNCTION_NAME\":{...}}]}. "
                             "Wait for results before making dependent calls. ",f);
            if (automatic) fputs(answer ? "For a final reply use {\"$answer\":{...}}. " :
                "For a final reply use {\"$answer\":\"your reply\"}. ",f);
            else fputs("You must call a tool. ",f);
            if (named) { fputs("Call ",f); json_raw(f,j,named); fputs(". ",f); }
            fputs("Tools: ",f); json_raw(f,j,tools);
            if (automatic && !stories) {
                fputs("\nUse the available tools to obtain missing facts before answering. "
                      "For requests about files or the workspace, inspect the relevant files first. "
                      "Never invent file contents or tool results. Reuse results already in the conversation. "
                      "If a tool reports invalid arguments, correct them before retrying. "
                      "Use $answer only when you can answer from the evidence "
                      "or when no tool is needed.",f);
            }
        }
        if (answer) { fputs("\nReturn a JSON object matching ",f); json_raw(f,j,format); }
        if (fclose(f)) { free(instruction); return "Cannot format instructions"; }
    }
    char *updated=rewrite(j,instruction,stories,root && (stories || qwen || !g->automatic));
    free(instruction);
    if (!updated) return "Expected text messages or tool history with tool_call_id";
    free(*body);
    *body=updated;
    return NULL;
}

const char *guide_prepare(Guide **out,char **body,int stories,int qwen) {
    *out=NULL;
    if (qwen!=GUIDE_QWEN4_NO_TOOLS && !strstr(*body,"\"tools\"") && !strstr(*body,"\"tool_choice\"") &&
        !strstr(*body,"\"response_format\"") && !strstr(*body,"\"tool_calls\"") &&
        !strstr(*body,"\"tool_call_id\"") && !strstr(*body,"\"parallel_tool_calls\"")) return NULL;
    Json j;
    if (!json_parse(&j,*body)) return "Invalid chat JSON";
    if (!json_is(&j,1,'{')) { json_free(&j); return "Expected a chat object"; }
    Guide *g=calloc(1,sizeof(Guide));
    const char *error=g ? prepare(g,&j,body,stories,qwen) : "Cannot allocate decoder";
    json_free(&j);
    if (error || !g->cursor.rule) guide_free(g);
    else *out=g;
    return error;
}

char *guide_result(Guide *g,int stream,int *call) {
    *call=0;
    Json j;
    if (!guide_done(g) || !json_parse(&j,g->data)) return NULL;
    char *result=NULL;
    if (!g->tools) result=raw(&j,1);
    else if (eq(&j,2,"$answer")) result=g->answer ? raw(&j,3) : json_string(&j,3);
    else {
        size_t n,list=eq(&j,2,"$calls") ? 3 : 0;
        FILE *f=open_memstream(&result,&n);
        if (f) {
            struct timespec now;
            clock_gettime(CLOCK_REALTIME,&now);
            int count=0,bad=0;
            for (size_t t=list ? json_first(&j,list) : 1;t;t=list ? json_next(&j,list,t) : 0) {
                char *args=raw(&j,t+2);
                if (!args) { bad=1; break; }
                if (count) fputc(',',f);
                fputc('{',f);
                if (stream) fprintf(f,"\"index\":%d,",count);
                fprintf(f,"\"id\":\"call_%ld_%ld_%d\",\"type\":\"function\",\"function\":{\"name\":",
                        now.tv_sec,now.tv_nsec,count);
                json_raw(f,&j,t+1);
                fputs(",\"arguments\":",f);
                json_quote(f,args);
                fputs("}}",f);
                free(args);
                count++;
            }
            if (fclose(f) || !count || bad) { free(result); result=NULL; }
            else *call=count;
        }
    }
    json_free(&j);
    return result;
}
