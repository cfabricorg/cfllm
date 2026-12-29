// Named chat and decision providers. Reserve one backend at a time and never
// replay a request after delivering any part of its response to the caller.
#include "providers.h"
#include "systemone.h"
#include "local.h"
#include "timing.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

// Load libcurl only for HTTP clients. Use the stable easy
// API option numbers so other builds need neither curl headers nor a link.
enum {
    WRITE_DATA=10001,URL=10002,WRITER=20011,TIMEOUT=13,POST_FIELDS=10015,
    HEADERS=10023,CONNECT_TIMEOUT=78,NO_SIGNAL=99,NO_PROXY=10177,
    RESPONSE_CODE=0x200002,CONTENT_TYPE=0x100012
};
static void *(*easy_init)(void);
static void (*easy_cleanup)(void *);
static int (*setopt)(void *,int,...);
static int (*getinfo)(void *,int,...);
static int (*perform)(void *);
static void *(*append)(void *,const char *);
static void (*free_list)(void *);

int providers_init(void) {
    void *lib=dlopen("libcurl.so.4",RTLD_NOW);
    if (!lib) lib=dlopen("libcurl.4.dylib",RTLD_NOW);
    if (!lib) return 1;
    int (*init)(long)=dlsym(lib,"curl_global_init");
    easy_init=dlsym(lib,"curl_easy_init");
    easy_cleanup=dlsym(lib,"curl_easy_cleanup");
    setopt=dlsym(lib,"curl_easy_setopt");
    getinfo=dlsym(lib,"curl_easy_getinfo");
    perform=dlsym(lib,"curl_easy_perform");
    append=dlsym(lib,"curl_slist_append");
    free_list=dlsym(lib,"curl_slist_free_all");
    return !init || !easy_init || !easy_cleanup || !setopt || !getinfo || !perform ||
           !append || !free_list || init(3);
}

typedef struct {
    int active;
    long calls,errors;
    double delay[4],retry;
} History;

static History history[16];
static int next;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;

void providers_list(int client,const Config *cfg,int metrics) {
    char buf[8192];
    int n=snprintf(buf,sizeof(buf),"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n"
                   "{\"object\":\"list\",\"data\":[");
    pthread_mutex_lock(&lock);
    for (int i=metrics ? 0 : -2;i<cfg->count;i++) {
        const char *name=i==-2 ? "auto" : i==-1 ? "cfllm-auto" : cfg->providers[i].name;
        if (metrics) {
            History *h=history+i;
            n+=snprintf(buf+n,sizeof(buf)-n,"%s{\"id\":\"%s\",\"active\":%d,\"calls\":%ld,"
                        "\"failures\":%ld,\"latency_ms\":[%.2f,%.2f,%.2f,%.2f]}",
                        i ? "," : "",name,h->active,h->calls,h->errors,
                        h->delay[0],h->delay[1],h->delay[2],h->delay[3]);
        } else {
            int kind=i<0 ? CHAT_ONLY : cfg->providers[i].systemone;
            const char *caps=kind==DECISION_ONLY ? ",\"capabilities\":[\"decision\"]" :
                kind==CHAT_ONLY ? "" : ",\"capabilities\":[\"completion\",\"decision\"]";
            n+=snprintf(buf+n,sizeof(buf)-n,"%s{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"cfllm\"%s}",
                        i==-2 ? "" : ",",name,caps);
        }
    }
    pthread_mutex_unlock(&lock);
    memcpy(buf+n,"]}\n",3);
    send_all(client,buf,n+3);
}

// Prefer healthy primaries over fallbacks. For adaptive routing, measure
// short/long and plain/tool traffic separately. Probe an unseen route
// before comparing its elapsed time with already sampled routes.
static int reserve(const Config *cfg,unsigned mask,int group,int pinned) {
    int best=-1,tier=99;
    double score=0,now=seconds();
    pthread_mutex_lock(&lock);
    for (int k=0;k<cfg->count;k++) {
        int i=cfg->strategy==ROUTE_ROUND_ROBIN ? (next+k)%cfg->count : k;
        if (!(mask&(1u<<i))) continue;
        History *h=history+i;
        int level=cfg->providers[i].fallback+2*(h->retry>now);
        double value=0;
        if (cfg->strategy==ROUTE_ADAPTIVE)
            value=h->delay[group] ? h->delay[group]*(1+h->active) : h->active*1000.0;
        if (level<tier || (level==tier && value<score)) {
            best=i;
            tier=level;
            score=value;
        }
    }
    if (!pinned) next=(best+1)%cfg->count;
    history[best].active++;
    history[best].calls++;
    pthread_mutex_unlock(&lock);
    return best;
}

static void finish(int i,int group,double ms,int failed) {
    pthread_mutex_lock(&lock);
    History *h=history+i;
    h->active--;
    if (failed) {
        h->errors++;
        h->retry=seconds()+10;
    } else {
        h->retry=0;
        h->delay[group]=h->delay[group] ? .75*h->delay[group]+.25*ms : ms;
    }
    pthread_mutex_unlock(&lock);
}

typedef struct {
    int fd,stream,started,raw;
    long status;
    const char *name;
    void *easy;
    size_t used,cap;
    char *data;
} Response;

static int deliver(Response *r,int stream) {
    char header[320];
    int n=snprintf(header,sizeof(header),"HTTP/1.1 %ld %s\r\nConnection: close\r\n"
        "Content-Type: %s\r\nX-CFLLM-Backend: %s\r\n\r\n",r->status,r->status==200 ? "OK" : "Error",
        stream ? "text/event-stream" : "application/json",r->name);
    r->started=1;
    return send_all(r->fd,header,n);
}

static size_t receive(char *ptr,size_t size,size_t count,void *arg) {
    Response *r=arg;
    size_t n=size*count;
    if (!r->status) {
        char *type=NULL;
        if (getinfo(r->easy,RESPONSE_CODE,&r->status) || getinfo(r->easy,CONTENT_TYPE,&type)) return 0;
        if (r->status==200 && r->stream && type && !strncasecmp(type,"text/event-stream",17))
            if (deliver(r,1)) return 0;
    }
    if (r->started) return send_all(r->fd,ptr,n) ? 0 : n;
    if (n>16777216-r->used) return 0;
    if (r->used+n+1>r->cap) {
        size_t cap=2*(r->used+n+1);
        char *data=realloc(r->data,cap);
        if (!data) return 0;
        r->cap=cap;
        r->data=data;
    }
    memcpy(r->data+r->used,ptr,n);
    r->used+=n;
    r->data[r->used]=0;
    return n;
}

static int header(void **list,const char *value) {
    void *updated=append(*list,value);
    if (!updated) return 1;
    *list=updated;
    return 0;
}

static int exchange(const Provider *p,const char *body,Response *r) {
    char auth[4096],url[560];
    const char *path=!body ? "models" : r->raw ? "completions" :
        p->systemone==DECISION_ONLY ? "systemone" : "chat/completions";
    snprintf(url,sizeof(url),"%s/%s",p->url,path);
    r->easy=easy_init();
    if (!r->easy) return 1;
    void *list=NULL;
    int bad=header(&list,"Content-Type: application/json") || header(&list,"Expect:");
    if (*p->key_env) {
        const char *key=getenv(p->key_env);
        if (!key || !*key || strlen(key)>4000 || strpbrk(key,"\r\n")) bad=1;
        else {
            snprintf(auth,sizeof(auth),"Authorization: Bearer %s",key);
            if (header(&list,auth)) bad=1;
        }
    }
    void *e=r->easy;
    bad=bad || setopt(e,URL,url) || setopt(e,NO_SIGNAL,1L) || setopt(e,NO_PROXY,"localhost,127.0.0.1") ||
        setopt(e,CONNECT_TIMEOUT,5L) || setopt(e,TIMEOUT,(long)p->timeout) ||
        setopt(e,HEADERS,list) || (body && setopt(e,POST_FIELDS,body)) ||
        setopt(e,WRITE_DATA,r) || setopt(e,WRITER,receive) || perform(e);
    easy_cleanup(e);
    free_list(list);
    return bad;
}

static int chat_decision(const Provider *p,const Json *j,Response *r,double deadline) {
    DecisionChat state={0};
    for (int mode=DECISION_LOGPROBS;mode<=DECISION_TEXT;) {
        int index=state.index;
        char *payload=systemone_chat_request(j,p->model,mode,index);
        if (!payload) {
            if (mode==DECISION_LOGPROBS) { mode++; continue; }
            return 1;
        }
        Provider chat=*p;
        chat.systemone=CHAT_ONLY;
        chat.timeout=(int)(deadline-seconds()+.999);
        int bad=chat.timeout<1 || exchange(&chat,payload,r);
        free(payload);
        if (bad) return 1;
        if (r->status==200) {
            if (!r->used || memchr(r->data,0,r->used)) return 1;
            char *result=systemone_chat_result(j,p->model,mode,r->data,&state);
            if (result) {
                free(r->data);
                r->data=result;
                r->used=strlen(result);
                return 0;
            }
            if (mode!=DECISION_LOGPROBS) return 1;
        } else if (mode==DECISION_TEXT || (r->status!=400 && r->status!=422)) return 0;
        if (index==state.index) mode++;
        free(r->data);
        *r=(Response){.fd=r->fd,.name=r->name};
    }
    return 1;
}

// A plain loopback gateway gives the requested model's own decision
// endpoint priority. Retry only an unsupported API on the same server.
static int unsupported(const Response *r) {
    if (r->status==405 || r->status==501) return 1;
    if (r->status==404) return !r->data || !strstr(r->data,"model");
    return r->status==400 && r->data &&
           (strstr(r->data,"not a llama.cpp decision model") ||
            strstr(r->data,"does not support decisions"));
}

void provider_decision(int client,int port,int timeout,const char *body,int length) {
    if (memchr(body,0,length)) { fail(client,400,"Invalid JSON"); return; }
    Provider p={.timeout=timeout,.systemone=DECISION_ONLY};
    snprintf(p.url,sizeof(p.url),"http://127.0.0.1:%d/v1",port);
    Response r={.fd=client,.name="loopback"};
    double start=seconds();
    int bad=exchange(&p,body,&r);
    if (!bad && unsupported(&r) && length<=65536) {
        Json j;
        if (json_parse(&j,body)) {
            char *name=json_string(&j,json_get(&j,1,"model"));
            if (name && *name && strlen(name)<sizeof(p.model) && !json_get(&j,1,"images") && systemone_valid(&j)) {
                strcpy(p.model,name);
                free(r.data);
                r=(Response){.fd=client,.name="loopback-chat"};
                bad=chat_decision(&p,&j,&r,start+timeout);
            }
            free(name);
            json_free(&j);
        }
    }
    if (!quiet) fprintf(stderr,"System One %s elapsed_ms=%.2f\n",r.name,1000*(seconds()-start));
    if (bad || !r.used || (r.status!=200 && r.status<400)) fail(client,502,"No usable provider decision");
    else if (!deliver(&r,0)) send_all(client,r.data,r.used);
    free(r.data);
}

// OpenAI normally encodes tool arguments as a JSON string. Accept objects
// too, and canonicalize both forms before comparing or saving the answer.
int provider_arguments(FILE *out,Json *j,size_t args) {
    int bad;
    if (json_is(j,args,'"')) {
        Json obj={0};
        char *data=json_string(j,args);
        bad=!data || !json_parse(&obj,data) || !json_is(&obj,1,'{') || !json_sorted(out,&obj,1);
        json_free(&obj);
        free(data);
    } else bad=!json_is(j,args,'{') || !json_sorted(out,j,args);
    return bad || ferror(out);
}

// Local benchmarks and distillation share the bounded transport without credentials.
char *provider_local(int port,const char *body,int raw) {
    Provider p={.timeout=600};
    snprintf(p.url,sizeof(p.url),"http://127.0.0.1:%d/v1",port);
    Response r={.raw=raw};
    if (exchange(&p,body,&r) || r.status!=200 || !r.used || memchr(r.data,0,r.used)) {
        fprintf(stderr,"Local request on port %d failed (HTTP %ld)\n",port,r.status);
        free(r.data);
        return NULL;
    }
    return r.data;
}

static int usable(Response *r,const Json *decision) {
    if (!r->used || memchr(r->data,0,r->used)) return 0;
    Json j;
    if (!json_parse(&j,r->data)) return 0;
    if (decision) {
        int ok=systemone_answers(decision,&j);
        json_free(&j);
        return ok;
    }
    size_t choice=json_first(&j,json_get(&j,1,"choices"));
    size_t msg=json_get(&j,choice,"message");
    char *text=json_string(&j,json_get(&j,msg,"content"));
    int ok=!json_get(&j,1,"error") && ((text && text[strspn(text," \t\r\n")]) ||
           json_first(&j,json_get(&j,msg,"tool_calls")) || json_first(&j,json_get(&j,msg,"content")));
    free(text);
    json_free(&j);
    return ok;
}

static char *request(const Json *j,size_t model,const Provider *p) {
    char *data=NULL;
    size_t bytes;
    FILE *f=open_memstream(&data,&bytes);
    if (!f) return NULL;
    size_t effort=p->drop_effort ? json_get(j,1,"reasoning_effort") : 0;
    fputs("{\"model\":",f);
    json_quote(f,p->model);
    for (size_t t=2;t<j->tokens[1].next;t=j->tokens[t+1].next) {
        if (t+1==model || t+1==effort) continue;
        fputc(',',f);
        json_raw(f,j,t);
        fputc(':',f);
        json_raw(f,j,t+1);
    }
    fputc('}',f);
    int bad=ferror(f);
    if (fclose(f) || bad) { free(data); return NULL; }
    return data;
}

void providers_request(int client,const Config *cfg,const char *body,int length,int decision) {
    Json j;
    if (memchr(body,0,length) || !json_parse(&j,body)) { fail(client,400,"Invalid JSON"); return; }
    size_t messages=json_get(&j,1,"messages"),model=json_get(&j,1,"model");
    char *alias=json_string(&j,model),*user=NULL;
    int stream=json_is(&j,json_get(&j,1,"stream"),'t');
    int tools=!decision && json_first(&j,json_get(&j,1,"tools"))!=0;
    int pinned=alias && strcmp(alias,"auto") && strcmp(alias,"cfllm-auto");
    int duplicates=0,fields=0;
    if (json_is(&j,1,'{')) for (size_t t=2;t<j.tokens[1].next;t=j.tokens[t+1].next) {
        if (++fields>256) { duplicates=1; break; }
        char *key=json_string(&j,t);
        if (!key || json_get(&j,1,key)!=t+1) duplicates=1;
        free(key);
    }
    if ((model && !alias) || duplicates || (decision ? !systemone_valid(&j) : !json_first(&j,messages))) {
        fail(client,400,decision ? "Expected state and valid System One questions" : "Expected a unique model and chat messages");
        goto done;
    }
    if (decision) messages=0;
    for (size_t t=json_first(&j,messages);t;t=json_next(&j,messages,t)) {
        char *role=json_string(&j,json_get(&j,t,"role"));
        if (role && !strcmp(role,"user")) {
            free(user);
            user=json_string(&j,json_get(&j,t,"content"));
        }
        if ((role && !strcmp(role,"tool")) || json_first(&j,json_get(&j,t,"tool_calls"))) tools=1;
        free(role);
    }
    int group=2*tools+(length>=4096);
    unsigned mask=0;
    for (int i=0;i<cfg->count;i++) {
        const Provider *p=cfg->providers+i;
        if (decision ? p->systemone==CHAT_ONLY : p->systemone==DECISION_ONLY) continue;
        // An explicit model selection authorizes this backend for this
        // request. Automatic routing still needs a configured decision pool.
        if (decision && !pinned && p->systemone==PINNED_DECISIONS) continue;
        if (pinned) {
            if (!strcmp(p->name,alias)) mask=1u<<i;
        } else if ((!tools || p->tools) && length<=p->max_bytes &&
                   (decision || !*p->match || (user && strstr(user,p->match)))) mask|=1u<<i;
    }
    if (!mask) { fail(client,pinned ? 404 : 503,pinned ? "Unknown backend" : "No eligible backend"); goto done; }
    while (mask) {
        int i=reserve(cfg,mask,group,pinned);
        const Provider *p=cfg->providers+i;
        mask&=~(1u<<i);
        double start=seconds();
        Response r={.fd=client,.name=p->name,.stream=stream};
        int failed;
        if (decision && p->systemone==CHAT_DECISIONS) failed=chat_decision(p,&j,&r,start+p->timeout);
        else {
            Provider target=*p;
            if (decision) target.systemone=DECISION_ONLY;
            char *payload=request(&j,model,&target);
            failed=!payload || exchange(&target,payload,&r);
            free(payload);
            if (!failed && decision && p->systemone==PINNED_DECISIONS && unsupported(&r) && !json_get(&j,1,"images")) {
                free(r.data);
                r=(Response){.fd=client,.name=p->name};
                failed=chat_decision(p,&j,&r,start+p->timeout);
            }
        }
        int retry=failed || !r.status || r.status==408 || r.status==429 || r.status>=500 ||
                  (r.status==200 && !r.started && (stream || !usable(&r,decision ? &j : NULL)));
        double ms=1000*(seconds()-start);
        finish(i,group,ms,retry);
        if (!quiet) fprintf(stderr,"route %s status=%ld elapsed_ms=%.2f retry=%d\n",
                            p->name,r.status,ms,retry && !r.started && mask);
        if (!r.started && (!retry || !mask)) {
            if (!failed && r.used && ((!retry && r.status==200) || r.status>=400)) {
                if (!deliver(&r,0)) send_all(client,r.data,r.used);
            } else fail(client,502,"No usable provider response");
        }
        free(r.data);
        if (r.started || !retry) break;
    }
done:
    free(alias);
    free(user);
    json_free(&j);
}
