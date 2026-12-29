// Split complete conversations before rendering individual assistant turns.
// Sort equivalence keys to join related rows, then order connected components
// by the digest of their distinct keys. Input order is retained in each file.
#include "chat.h"
#include "reader.h"
#include "sha256.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    char *text;
    size_t parent,weight;
    int dev,turns;
} Entry;

typedef struct {
    char *key;
    size_t row;
} Key;

typedef struct {
    size_t root;
    unsigned char order[32];
} Group;

typedef struct {
    Entry *entries;
    Key *keys;
    size_t rows,count;
} Split;

static size_t root(Entry *rows,size_t i) {
    while (i!=rows[i].parent) {
        rows[i].parent=rows[rows[i].parent].parent;
        i=rows[i].parent;
    }
    return i;
}

static int by_key(const void *a,const void *b) {
    const Key *x=a,*y=b;
    return strcmp(x->key,y->key);
}

static int by_group(const void *a,const void *b) {
    const Key *x=a,*y=b;
    if (x->row!=y->row) return x->row<y->row ? -1 : 1;
    return by_key(a,b);
}

static int by_digest(const void *a,const void *b) {
    const Group *x=a,*y=b;
    return memcmp(x->order,y->order,32);
}

static int add(Split *s,const char *prefix,const char *text,int words) {
    size_t length=strlen(prefix);
    char *key=malloc(length+strlen(text)+1);
    if (!key) return 1;
    memcpy(key,prefix,length);
    size_t n=length;
    if (words<0) strcpy(key+n,text);
    else {
        int gap=0;
        for (const unsigned char *p=(const unsigned char *)text;*p;p++) {
            if (isspace(*p) || (words && *p<128 && !isalnum(*p) && *p!='_')) {
                gap=n>length;
                continue;
            }
            if (gap) key[n++]=' ';
            key[n++]=tolower(*p);
            gap=0;
        }
        key[n]=0;
    }
    if (!(s->count%1024)) {
        Key *keys=realloc(s->keys,(s->count+1024)*sizeof(Key));
        if (!keys) { free(key); return 1; }
        s->keys=keys;
    }
    s->keys[s->count].key=key;
    s->keys[s->count++].row=s->rows-1;
    return 0;
}

static int collect(Split *s,TrainChat *c) {
    Json *j=&c->j;
    int trace=c->results!=0,bad=0,calls=0;
    char *keys=NULL;
    size_t size=0;
    FILE *seq=c->calls ? open_memstream(&keys,&size) : NULL;
    if (c->calls && !seq) return 1;
    if (trace) fputc('[',seq);
    for (int i=0;i<c->count && !bad;i++) {
        const TrainMessage *m=c->items+i;
        if (m->role==TrainUser) bad=add(s,"user:",m->content,1);
        if (m->role!=TrainAssistant) continue;
        if ((!trace || !m->fn) && *m->content) bad=add(s,"target:",m->content,0);
        if (!m->fn || bad) continue;
        size_t args=json_get(j,m->fn,"arguments");
        if (trace) {
            // A common intermediate step is insufficient to identify a task.
            char *text=NULL;
            size_t len=0;
            FILE *out=open_memstream(&text,&len);
            if (!out) { bad=1; break; }
            bad=!json_sorted(out,j,args);
            if (fclose(out) || bad || !text) { free(text); bad=1; break; }
            if (calls++) fputs(", ",seq);
            fputc('[',seq);
            json_quote(seq,m->definition->name);
            fputs(", ",seq);
            json_quote(seq,text);
            fputc(']',seq);
            free(text);
        } else {
            // A standalone tool selection and its text twin share a target.
            fprintf(seq,"%s:",m->definition->name);
            bad=!json_sorted(seq,j,args);
            char *cmd=json_string(j,json_get(j,args,"command"));
            if (cmd && !bad) bad=add(s,"target:",cmd,0);
            free(cmd);
        }
    }
    if (seq) {
        if (trace) fputc(']',seq);
        if (fclose(seq) || !keys) bad=1;
        if (!bad) bad=add(s,trace ? "sequence:" : "tool:",keys,-1);
        free(keys);
    }
    return bad;
}

static int read_rows(FILE *f,Split *s) {
    long line=0;
    char buf[65536];
    for (;;) {
        int rc=training_line(f,buf,sizeof(buf),&line);
        if (!rc) return 0;
        if (rc<0) break;
        if (!(s->rows%512)) {
            Entry *rows=realloc(s->entries,(s->rows+512)*sizeof(Entry));
            if (!rows) return 1;
            s->entries=rows;
        }
        Entry *row=s->entries+s->rows;
        row->parent=s->rows++;
        row->weight=1;
        row->dev=0;
        row->text=strdup(buf);
        TrainChat c={0};
        int bad=!row->text || train_chat(&c,buf) || collect(s,&c);
        row->turns=c.turns;
        train_chat_free(&c);
        if (bad) break;
    }
    fprintf(stderr,"Cannot split input at line %ld\n",line);
    return 1;
}

static int assign(Split *s,int percent,const char *seed,size_t *groups) {
    Entry *rows=s->entries;
    Key *keys=s->keys;
    if (s->rows<2 || !s->count) return 1;
    qsort(keys,s->count,sizeof(Key),by_key);
    for (size_t i=1;i<s->count;i++) {
        if (strcmp(keys[i-1].key,keys[i].key)) continue;
        size_t a=root(rows,keys[i-1].row),b=root(rows,keys[i].row);
        if (a==b) continue;
        if (rows[a].weight<rows[b].weight) { size_t t=a; a=b; b=t; }
        rows[b].parent=a;
        rows[a].weight+=rows[b].weight;
    }
    for (size_t i=0;i<s->count;i++) keys[i].row=root(rows,keys[i].row);
    qsort(keys,s->count,sizeof(Key),by_group);
    Group *order=calloc(s->rows,sizeof(Group));
    if (!order) return 1;
    size_t count=0;
    for (size_t i=0;i<s->count;) {
        Group *g=order+count++;
        g->root=keys[i].row;
        CfPkgSha256 hash;
        cfpkg_sha256_init(&hash);
        cfpkg_sha256_update(&hash,seed,strlen(seed));
        const char *last=NULL;
        while (i<s->count && keys[i].row==g->root) {
            const char *key=keys[i++].key;
            if (last && !strcmp(last,key)) continue;
            cfpkg_sha256_update(&hash,"\0",1);
            cfpkg_sha256_update(&hash,key,strlen(key));
            last=key;
        }
        cfpkg_sha256_final(&hash,g->order);
    }
    *groups=count;
    qsort(order,count,sizeof(Group),by_digest);
    size_t amount=s->rows*percent,goal=amount/100,dev=0;
    if (amount%100>50 || (amount%100==50 && (goal&1))) goal++;
    if (!goal) goal=1;
    for (size_t i=0;i<count && dev<goal;i++) {
        Entry *r=rows+order[i].root;
        if (r->weight<2*(goal-dev) && dev+r->weight<s->rows) {
            r->dev=1;
            dev+=r->weight;
        }
    }
    // A very small split or very large groups may leave no candidate.
    if (!dev && count>1) {
        Entry *small=rows+order[0].root;
        for (size_t i=1;i<count;i++) {
            Entry *r=rows+order[i].root;
            if (r->weight<small->weight) small=r;
        }
        dev=small->weight;
        small->dev=1;
    }
    free(order);
    return !dev || dev==s->rows;
}

static int write_rows(Split *s,const char *train,const char *dev,size_t groups) {
    FILE *out[2]={NULL,NULL};
    out[0]=fopen(train,"wbx");
    if (!out[0]) { perror(train); return 1; }
    out[1]=fopen(dev,"wbx");
    if (!out[1]) { perror(dev); fclose(out[0]); unlink(train); return 1; }
    size_t counts[2]={0},turns[2]={0};
    int bad=0;
    for (size_t i=0;i<s->rows;i++) {
        int k=s->entries[root(s->entries,i)].dev;
        counts[k]++;
        turns[k]+=s->entries[i].turns;
        if (fprintf(out[k],"%s\n",s->entries[i].text)<0) { bad=1; break; }
    }
    for (int i=0;i<2;i++) if (fclose(out[i])) bad=1;
    if (bad) { unlink(train); unlink(dev); return 1; }
    printf("{\"groups\":%zu,\"train_rows\":%zu,\"eval_rows\":%zu,\"train_turns\":%zu,\"eval_turns\":%zu}\n",
           groups,counts[0],counts[1],turns[0],turns[1]);
    return fflush(stdout) || ferror(stdout);
}

int split_training(int argc,char **argv) {
    if (argc<5) goto usage;
    const char *seed="42";
    int percent=10;
    for (int i=5;i<argc;i+=2) {
        if (i+1>=argc) goto usage;
        const char *v=argv[i+1];
        if (!*v || strlen(v)>9 || v[strspn(v,"0123456789")]) goto usage;
        if (!strcmp(argv[i],"--seed")) seed=v;
        else if (!strcmp(argv[i],"--percent") && atoi(v)>0 && atoi(v)<100) percent=atoi(v);
        else goto usage;
    }
    FILE *input=!strcmp(argv[2],"-") ? stdin : fopen(argv[2],"rb");
    if (!input) { perror(argv[2]); return 1; }
    Split s={0};
    size_t groups=0;
    int bad=read_rows(input,&s);
    if (input!=stdin) fclose(input);
    if (!bad && assign(&s,percent,seed,&groups)) {
        fprintf(stderr,"Need at least two independent conversation groups\n");
        bad=1;
    }
    if (!bad) bad=write_rows(&s,argv[3],argv[4],groups);
    for (size_t i=0;i<s.rows;i++) free(s.entries[i].text);
    for (size_t i=0;i<s.count;i++) free(s.keys[i].key);
    free(s.keys);
    free(s.entries);
    return bad;
usage:
    fprintf(stderr,"cfllm split INPUT.jsonl NEW_TRAIN NEW_DEV [--percent N] [--seed N]\n");
    return 1;
}
