// Offline model discovery. Never call model_path here: a miss would pull
// weights, and arbitrary user URLs can include private query parameters.
#include "pull.h"
#include "cli.h"
#include "config.h"
#include "output.h"
#include "models/gguf.h"
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

enum { CACHED, LOCAL, AVAILABLE, INCOMPLETE };
static const char *status[]={"cached","local","available","incomplete"};
typedef struct {
    const ModelPin *pin;
    const char *format;
    char name[256],arch[128],path[1024],profile[1024];
    int state;
    long bytes;
    unsigned long dev,ino;
} Entry;

typedef struct {
    Entry *entries;
    int count,capacity;
} Inventory;

static const char *filename(const char *path) {
    const char *p=strrchr(path,'/');
    return p ? p+1 : path;
}

static int suffix(const char *path,const char *ext) {
    size_t n=strlen(path),k=strlen(ext);
    return n>=k && !strcasecmp(path+n-k,ext);
}

static Entry *append(Inventory *inv,const struct stat *st) {
    if (inv->count==inv->capacity) {
        int n=inv->capacity ? 2*inv->capacity : 32;
        Entry *p=realloc(inv->entries,n*sizeof(Entry));
        if (!p) return NULL;
        inv->entries=p;
        inv->capacity=n;
    }
    Entry *e=inv->entries+inv->count++;
    memset(e,0,sizeof(*e));
    if (st) {
        e->dev=st->st_dev;
        e->ino=st->st_ino;
        e->bytes=st->st_size;
    }
    return e;
}

static int pinned(Inventory *inv) {
    char path[1024];
    const ModelPin *p;
    int complete;
    for (int i=0;(p=bundle_pin(i,path,&complete));i++) {
        struct stat st;
        int found=!stat(path,&st);
        Entry *e=append(inv,found ? &st : NULL);
        if (!e) return 1;
        e->pin=p;
        e->format="SafeTensors";
        e->bytes=p->bytes;
        strcpy(e->name,p->name);
        e->state=!found ? AVAILABLE : complete ? CACHED : INCOMPLETE;
        if (found) strcpy(e->path,path);
    }
    for (int i=0;(p=model_pin(i,path));i++) {
        struct stat st;
        int found=!stat(path,&st) && S_ISREG(st.st_mode);
        Entry *e=append(inv,found ? &st : NULL);
        if (!e) return 1;
        e->pin=p;
        e->format=suffix(path,".strata") ? "SQ15" : suffix(path,".safetensors") ?
                  (diffusion_mode(p->name) ? "SafeTensors" : "Assistant") :
                  strstr(p->name,":mmproj") ? "Projector" : "GGUF";
        strcpy(e->name,p->name);
        e->state=!found ? AVAILABLE : st.st_size==p->bytes && !access(path,R_OK) ? CACHED : INCOMPLETE;
        if (found && e->state==CACHED && suffix(path,".gguf")) {
            GgufInfo info;
            char label[256];
            if (gguf_describe(path,&info,label)) e->state=INCOMPLETE;
            else strcpy(e->arch,info.arch);
        }
        if (found) strcpy(e->path,path);
        else e->bytes=p->bytes;
    }
    return 0;
}

static void attach(Entry *e,const char *profile) {
    if (profile && (!*e->profile || strlen(profile)<strlen(e->profile) ||
        (strlen(profile)==strlen(e->profile) && strcmp(profile,e->profile)<0))) strcpy(e->profile,profile);
}

static int local_file(Inventory *inv,const char *path,const char *profile,int directory) {
    const char *base=filename(path);
    int hashed=strlen(base)==69 && strspn(base,"0123456789abcdef")==64 && suffix(base,".gguf");
    int cached=hashed && !strncmp(path,"build/models/",13);
    struct stat st;
    if (stat(path,&st) || access(path,R_OK)) return 0;
    if (directory ? !S_ISDIR(st.st_mode) : !S_ISREG(st.st_mode) || !st.st_size) return 0;
    for (int i=0;i<inv->count;i++) {
        Entry *e=inv->entries+i;
        if (*e->path && e->dev==st.st_dev && e->ino==st.st_ino) {
            // A symlink can precede its cache target in readdir order.
            int shorter=strlen(path)<strlen(e->path) ||
                (strlen(path)==strlen(e->path) && strcmp(path,e->path)<0);
            if (!e->pin && (cached || (e->state==LOCAL && shorter))) {
                if (cached) e->state=CACHED;
                strcpy(e->path,path);
            }
            attach(e,profile);
            return 0;
        }
    }
    const char *format=NULL;
    char name[256]={0};
    GgufInfo info={0};
    if (directory) format="Snapshot";
    else if (suffix(path,".strata")) format="SQ15";
    else if (suffix(path,".safetensors")) format="SafeTensors";
    else if (profile && suffix(path,".bin")) format="BIN";
    else {
        if (gguf_describe(path,&info,name)) return 0;
        format="GGUF";
    }
    Entry *e=append(inv,&st);
    if (!e) return 1;
    e->state=cached ? CACHED : LOCAL;
    e->format=format;
    if (directory) e->bytes=0;
    strcpy(e->path,path);
    strcpy(e->arch,info.arch);
    if (hashed && !*name) snprintf(e->name,sizeof(e->name),"%s-%.10s",info.arch,base);
    else snprintf(e->name,sizeof(e->name),"%s",*name && (hashed || strcmp(name,info.arch)) ? name : directory ? filename(profile) : base);
    attach(e,profile);
    return 0;
}

static int profile_file(Inventory *inv,const char *path) {
    Config cfg={0};
    if (read_model_profile(path,&cfg)) return 0;
    if (model_remote(cfg.weights)) {
        for (int i=0;i<inv->count;i++) {
            Entry *e=inv->entries+i;
            if (e->pin && (!strcmp(cfg.weights,e->name) || !strcmp(cfg.weights,e->pin->url)))
                attach(e,path);
        }
        return 0;
    }
    return local_file(inv,cfg.weights,path,cfg.snapshot || cfg.profile==PROFILE_QWEN3);
}

enum { MODELS, PROFILES, HUB, BLOBS };
static int scan(Inventory *inv,const char *path,int mode,int depth,int explicit) {
    DIR *dir=opendir(path);
    if (!dir) {
        if (explicit) perror(path);
        return explicit;
    }
    int bad=0;
    struct dirent *entry;
    while ((entry=readdir(dir))) {
        const char *name=entry->d_name;
        if (name[0]=='.' || suffix(name,".lock") || suffix(name,".part")) continue;
        char child[1024];
        int n=snprintf(child,sizeof(child),"%s/%s",path,name);
        if (n<0 || n>=sizeof(child)) continue;
        struct stat st;
        if (lstat(child,&st)) continue;
        if (S_ISDIR(st.st_mode)) {
            // Hub snapshots link to blobs. Visit the named files only.
            if (mode==HUB && ((!depth && strncmp(name,"models--",8)) ||
                (depth==1 && strcmp(name,"snapshots")))) continue;
            if (depth<12 && mode!=BLOBS && (mode!=PROFILES || !depth))
                bad=scan(inv,child,mode,depth+1,0);
        } else if (S_ISREG(st.st_mode) || S_ISLNK(st.st_mode)) {
            if (mode==PROFILES) {
                if (suffix(name,".toml") && !stat(child,&st) && S_ISREG(st.st_mode))
                    bad=profile_file(inv,child);
            } else if (mode==BLOBS || suffix(name,".gguf") ||
                       (mode==MODELS && (suffix(name,".safetensors") || suffix(name,".strata"))))
                bad=local_file(inv,child,NULL,0);
        }
        if (bad) break;
    }
    closedir(dir);
    return bad;
}

static int compare(const void *a,const void *b) {
    const Entry *x=a,*y=b;
    if (x->state!=y->state) return x->state-y->state;
    int cmp=strcasecmp(x->name,y->name);
    return cmp ? cmp : strcmp(x->path,y->path);
}

static void json_string(const char *s) {
    if (*s) quote_output(stdout,s,strlen(s));
    else fputs("null",stdout);
}

// Keep terminal control characters in file names and metadata inert.
static void printable(char *s) {
    for (;*s;s++) if ((unsigned char)*s<32 || *s==127) *s='?';
}

static void print_entry(Entry *e,int paths,int search) {
    if (cli_json) {
        fputs("{\"name\":",stdout); json_string(e->name);
        printf(",\"status\":\"%s\",\"format\":\"%s\",\"bytes\":",status[e->state],e->format);
        if (e->bytes) printf("%ld",e->bytes); else fputs("null",stdout);
        fputs(",\"architecture\":",stdout); json_string(e->arch);
        fputs(",\"path\":",stdout); json_string(e->path);
        fputs(",\"profile\":",stdout); json_string(e->profile);
        fputs(",\"shortcut\":",stdout); json_string(e->pin ? e->name : "");
        if (search) { fputs(",\"url\":",stdout); json_string(e->pin->url); }
        putchar('}');
    } else {
        char size[32]="-";
        if (e->bytes>=1000000000) snprintf(size,sizeof(size),"%.2f GB",e->bytes/1e9);
        else if (e->bytes>=1000000) snprintf(size,sizeof(size),"%.1f MB",e->bytes/1e6);
        else if (e->bytes) snprintf(size,sizeof(size),"%ld B",e->bytes);
        printable(e->name); printable(e->path); printable(e->profile);
        printf("%-10s %-25s %9s  %-11s ",status[e->state],e->name,size,e->format);
        if (search) {
            const char *repo=e->pin->url+strlen("https://huggingface.co/");
            const char *rev=strstr(repo,"/resolve/");
            printf("cfllm pull %-22s  %.*s\n",e->name,(int)(rev ? rev-repo : strlen(repo)),repo);
        }
        else if (e->state==AVAILABLE) printf("cfllm pull %s\n",e->name);
        else if (!paths && *e->profile && e->state!=INCOMPLETE) puts(e->profile);
        else if (!paths && e->pin && e->state==CACHED && !strcmp(e->format,"GGUF")) printf("cfllm inspect %s\n",e->name);
        else puts(e->path);
    }
}

static int contains(const char *text,const char *term) {
    size_t n=strlen(term);
    for (;*text;text++) if (!strncasecmp(text,term,n)) return 1;
    return !n;
}

static int matches(const Entry *e,int argc,char **argv) {
    if (strcmp(e->format,"GGUF")) return 0;
    for (int i=2;i<argc;i++)
        if (!contains(e->name,argv[i]) && !contains(e->pin->url,argv[i])) return 0;
    return 1;
}

static int discover(Inventory *inv) {
    if (scan(inv,"build/models",MODELS,0,0) || scan(inv,"models",MODELS,0,0)) return 1;
    const char *home=getenv("HOME");
    const char *hub=getenv("HF_HUB_CACHE"),*hf=getenv("HF_HOME"),*ollama=getenv("OLLAMA_MODELS");
    const char *roots[]={home,home,hub,hf,ollama,home};
    const char *tails[]={"models",".cache/huggingface/hub","","hub","blobs",".ollama/models/blobs"};
    int modes[]={MODELS,HUB,HUB,HUB,BLOBS,BLOBS};
    for (int i=0;i<6;i++) {
        if (!roots[i] || !*roots[i]) continue;
        char path[1024];
        int n=snprintf(path,sizeof(path),"%s%s%s",roots[i],*tails[i] ? "/" : "",tails[i]);
        if (n>0 && n<sizeof(path) && scan(inv,path,modes[i],0,0)) return 1;
    }
    return scan(inv,"etc",PROFILES,0,0);
}

int list_models(int argc,char **argv) {
    Inventory inv={0};
    int filter=0,bad=1,paths=0;
    int search=!strcmp(argv[1],"search");
    if (pinned(&inv) || (!search && discover(&inv))) goto done;
    for (int i=2;i<argc;i++) {
        if (search) {
            if (*argv[i]=='-') { cli_usage("search"); goto done; }
            continue;
        }
        const char *path=argv[i];
        if (!strcmp(path,"--paths")) { paths=1; continue; }
        if (!strcmp(path,"--local") || !strcmp(path,"--available") || !strcmp(path,"--all")) {
            if (filter) { cli_usage("list"); goto done; }
            filter=!strcmp(path,"--local") ? 1 : !strcmp(path,"--available") ? 2 : 3;
            continue;
        }
        if (*path=='-') { cli_usage("list"); goto done; }
        struct stat st;
        if (strlen(path)>=1024) { fprintf(stderr,"Model path too long\n"); goto done; }
        if (stat(path,&st)) { perror(path); goto done; }
        if (S_ISDIR(st.st_mode)) {
            if (scan(&inv,path,MODELS,0,1)) goto done;
        } else if (!S_ISREG(st.st_mode)) { fprintf(stderr,"Expected a file or directory\n"); goto done; }
        else if (suffix(path,".toml") ? profile_file(&inv,path) : local_file(&inv,path,NULL,0)) goto done;
    }
    qsort(inv.entries,inv.count,sizeof(Entry),compare);
    int count=0;
    if (cli_json) fputs("{\"models\":[",stdout);
    else if (search) puts("Status     Model                          Size  Format      Command                            Hugging Face repository");
    else puts("Status     Model                          Size  Format      Path or command");
    for (int i=0;i<inv.count;i++) {
        Entry *e=inv.entries+i;
        if (search) { if (!matches(e,argc,argv)) continue; }
        else if ((!filter && e->state==AVAILABLE) || (filter==1 && e->state>LOCAL) || (filter==2 && e->state!=AVAILABLE)) continue;
        if (cli_json && count) putchar(',');
        print_entry(e,paths,search);
        count++;
    }
    if (cli_json) puts("]}");
    else if (!count) puts("No matching models.");
    bad=0;
done:
    free(inv.entries);
    return bad;
}
