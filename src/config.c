#include "config.h"
#include "pull.h"
#include "capabilities.h"
#include "output.h"
#include "models/qwen4.h"
#include "models/gemma4.h"
#include "toml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int number(CfPkgTomlValue *v, int max) {
    if (!v || v->kind != CFPKG_TOML_INTEGER || v->as.integer < 1 || v->as.integer > max) return 0;
    return (int)v->as.integer;
}

static int file_path(CfPkgTomlValue *local, const char *name, char *path, const char *config) {
    size_t n = 0;
    const char *s = cfpkg_toml_table_get_string(local, name, &n);
    if (!s || !n || n >= 1024 || strlen(s) != n) return 1;
    if (!strncmp(s,"~/",2)) {
        const char *home=getenv("HOME");
        if (!home || !*home || strlen(home)+n>1024) return 1;
        strcpy(path,home);
        strcat(path,s+1);
        return 0;
    }
    const char *slash = strrchr(config,'/');
    size_t dir = slash && s[0] != '/' ? (size_t)(slash-config+1) : 0;
    if (dir >= 1024-n) return 1;
    memcpy(path,config,dir);
    strcpy(path+dir,s);
    return 0;
}

int set_gpt_effort(Config *cfg,const char *level) {
    if (strcmp(level,"low") && strcmp(level,"medium") && strcmp(level,"high") &&
        strcmp(level,"off") && strcmp(level,"none")) return 1;
    strcpy(cfg->reasoning_effort,level);
    return 0;
}

// Shared server learners are process-local. Only Gemma supports a
// writable file, which is parsed separately in checkpoint().
static int memory_option(CfPkgTomlValue *model,Config *cfg,const char *config) {
    if (cfpkg_toml_table_get(model,"learn_from") &&
        file_path(model,"learn_from",cfg->learn_from,config)) return 1;
    CfPkgTomlValue *v=cfpkg_toml_table_get(model,"learn");
    if (!v) return 0;
    if (v->kind!=CFPKG_TOML_BOOL) return 1;
    cfg->learn_set=1;
    if (v->as.boolean) strcpy(cfg->learn,":memory:");
    return 0;
}

// These profiles describe one checkpoint. Qwen3 and Gemma use their
// existing prompt decoders. Inkling defaults to the Strata engine.
static int checkpoint(CfPkgTomlValue *model,Config *cfg,const char *config) {
    if (model->kind!=CFPKG_TOML_TABLE) return 1;
    int keys=1;
    if (cfg->profile==PROFILE_INKLING) {
        CfPkgTomlValue *native=cfpkg_toml_table_get(model,"native");
        if (native && native->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->native_ink=native && native->as.boolean;
        keys+=native!=NULL;
    }
    size_t n;
    if (cfpkg_toml_table_get(model,"device")) {
        const char *name=cfpkg_toml_table_get_string(model,"device",&n);
        if (!name || strlen(name)!=n) return 1;
        if (!strcmp(name,"cuda")) cfg->device=DEVICE_CUDA;
        else if (!strcmp(name,"hip")) cfg->device=DEVICE_HIP;
        else if (cfg->profile==PROFILE_GEMMA4 && !strcmp(name,"metal")) cfg->device=DEVICE_METAL;
        else if ((cfg->profile==PROFILE_INKLING && !cfg->native_ink) || strcmp(name,"cpu")) return 1;
        keys++;
    } else if (cfg->profile==PROFILE_INKLING) return 1;
    if (cfg->profile==PROFILE_QWEN3 || cfg->profile==PROFILE_GEMMA4) {
        if (cfpkg_toml_table_get(model,"learn_from")) {
            if (file_path(model,"learn_from",cfg->learn_from,config)) return 1;
            keys++;
        }
        CfPkgTomlValue *learn=cfpkg_toml_table_get(model,"learn");
        if (learn) {
            cfg->learn_set=1;
            if (learn->kind==CFPKG_TOML_BOOL)
                strcpy(cfg->learn,learn->as.boolean ? ":memory:" : "");
            else {
                const char *path=cfpkg_toml_table_get_string(model,"learn",&n);
                if (!path || strlen(path)!=n) return 1;
                if (!strcmp(path,":memory:")) strcpy(cfg->learn,path);
                else if (cfg->profile!=PROFILE_GEMMA4 || file_path(model,"learn",cfg->learn,config))
                    return 1;
            }
            keys++;
        }
    }
    if (cfg->profile==PROFILE_QWEN3) {
        CfPkgTomlValue *tiles=cfpkg_toml_table_get(model,"tensor_cores");
        if (tiles && tiles->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->tensor_cores=tiles && tiles->as.boolean;
        keys+=tiles!=NULL;
        CfPkgTomlValue *threads=cfpkg_toml_table_get(model,"threads");
        CfPkgTomlValue *raw=cfpkg_toml_table_get(model,"raw");
        cfg->threads=threads ? number(threads,16) : 8;
        if (!cfg->threads || (raw && raw->kind!=CFPKG_TOML_BOOL)) return 1;
        cfg->raw=raw && raw->as.boolean;
        keys+=(threads!=NULL)+(raw!=NULL);
    } else if (cfg->profile==PROFILE_GEMMA4) {
        CfPkgTomlValue *ctx=cfpkg_toml_table_get(model,"context");
        cfg->context=ctx ? number(ctx,G4_CONTEXT) : G4_DEFAULT;
        if (!cfg->context) return 1;
        keys+=ctx!=NULL;
        if (cfpkg_toml_table_get(model,"assistant")) {
            const char *name=cfpkg_toml_table_get_string(model,"assistant",&n);
            if (!name || strlen(name)!=n) return 1;
            if (!strcmp(name,"auto")) cfg->mtp=1;
            else if (file_path(model,"assistant",cfg->draft,config)) return 1;
            keys++;
        }
    } else if (cfg->profile==PROFILE_INKLING) {
        CfPkgTomlValue *ctx=cfpkg_toml_table_get(model,"context");
        CfPkgTomlValue *port=cfpkg_toml_table_get(model,"port");
        CfPkgTomlValue *draft=cfpkg_toml_table_get(model,"dflash");
        cfg->context=ctx ? number(ctx,cfg->native_ink ? 32768 : 1048576) : 8192;
        cfg->port=port ? number(port,65535) : 8181;
        if (!cfg->context || !cfg->port) return 1;
        if (!cfg->native_ink && cfg->port==8102) return 1; // Reserved for the local Strata process.
        if (draft && draft->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->dflash=draft && draft->as.boolean;
        keys+=(ctx!=NULL)+(port!=NULL)+(draft!=NULL);
        if (cfg->native_ink) {
            CfPkgTomlValue *threads=cfpkg_toml_table_get(model,"threads");
            cfg->threads=threads ? number(threads,64) : 8;
            if (!cfg->threads || cfg->dflash) return 1;
            keys+=threads!=NULL;
        }
    }
    if (model->as.table.count!=keys) return 1;
    const char *path=cfpkg_toml_table_get_string(model,"weights",&n);
    if (!path || strlen(path)!=n) return 1;
    if (cfg->profile==PROFILE_GEMMA4 && !strcmp(path,"gemma4:31b")) {
        strcpy(cfg->weights,path);
        return 0;
    }
    return file_path(model,"weights",cfg->weights,config);
}

static int provider_field(CfPkgTomlValue *t,const char *key,char *dst,int cap) {
    size_t n;
    const char *s=cfpkg_toml_table_get_string(t,key,&n);
    if (!s || !n || n>=cap || strlen(s)!=n || strpbrk(s,"\r\n")) return 1;
    strcpy(dst,s);
    return 0;
}

static int providers(CfPkgTomlValue *router,Config *cfg) {
    if (router->kind!=CFPKG_TOML_TABLE || router->as.table.count!=2) return 1;
    char strategy[32];
    if (provider_field(router,"strategy",strategy,sizeof(strategy))) return 1;
    if (!strcmp(strategy,"adaptive")) cfg->strategy=ROUTE_ADAPTIVE;
    else if (!strcmp(strategy,"priority")) cfg->strategy=ROUTE_PRIORITY;
    else if (!strcmp(strategy,"round_robin")) cfg->strategy=ROUTE_ROUND_ROBIN;
    else return 1;
    CfPkgTomlValue *array=cfpkg_toml_table_get(router,"backends");
    if (!array || array->kind!=CFPKG_TOML_ARRAY || !array->as.array.count || array->as.array.count>16) return 1;
    cfg->count=array->as.array.count;
    for (int i=0;i<cfg->count;i++) {
        CfPkgTomlValue *t=array->as.array.items[i];
        Provider *p=cfg->providers+i;
        if (t->kind!=CFPKG_TOML_TABLE ||
            provider_field(t,"name",p->name,sizeof(p->name)) || !strcmp(p->name,"auto") || !strcmp(p->name,"cfllm-auto") ||
            p->name[strspn(p->name,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:")] ||
            provider_field(t,"model",p->model,sizeof(p->model)) ||
            provider_field(t,"url",p->url,sizeof(p->url))) return 1;
        for (int j=0;j<i;j++) if (!strcmp(p->name,cfg->providers[j].name)) return 1;
        CfPkgTomlValue *drop=cfpkg_toml_table_get(t,"drop_effort");
        CfPkgTomlValue *decision=cfpkg_toml_table_get(t,"systemone");
        CfPkgTomlValue *key=cfpkg_toml_table_get(t,"key_env"),*match=cfpkg_toml_table_get(t,"match");
        CfPkgTomlValue *tools=cfpkg_toml_table_get(t,"tools"),*fallback=cfpkg_toml_table_get(t,"fallback");
        CfPkgTomlValue *max=cfpkg_toml_table_get(t,"max_bytes"),*timeout=cfpkg_toml_table_get(t,"timeout");
        if ((key && provider_field(t,"key_env",p->key_env,sizeof(p->key_env))) ||
            (match && provider_field(t,"match",p->match,sizeof(p->match))) ||
            (tools && tools->kind!=CFPKG_TOML_BOOL) || (fallback && fallback->kind!=CFPKG_TOML_BOOL) ||
            (drop && drop->kind!=CFPKG_TOML_BOOL) ||
            t->as.table.count!=3+(decision!=NULL)+(drop!=NULL)+(key!=NULL)+(match!=NULL)+(tools!=NULL)+(fallback!=NULL)+(max!=NULL)+(timeout!=NULL)) return 1;
        if (!decision) p->systemone=PINNED_DECISIONS;
        else if (decision->kind==CFPKG_TOML_BOOL) p->systemone=decision->as.boolean ? DECISION_ONLY : CHAT_ONLY;
        else if (decision) {
            char mode[16];
            if (provider_field(t,"systemone",mode,sizeof(mode)) || strcmp(mode,"chat")) return 1;
            p->systemone=CHAT_DECISIONS;
        }
        if (p->systemone==DECISION_ONLY && (match || drop || tools)) return 1;
        p->drop_effort=drop && drop->as.boolean;
        p->tools=tools && tools->as.boolean;
        p->fallback=fallback && fallback->as.boolean;
        p->max_bytes=max ? number(max,67108864) : cfg->max_body;
        p->timeout=timeout ? number(timeout,3600) : cfg->idle;
        if (!p->timeout || !p->max_bytes || strpbrk(p->url," ?#@\t\\") || p->url[strlen(p->url)-1]=='/') return 1;
        // The gateway accepts OpenAI-compatible HTTPS endpoints and local HTTP workers.
        if (!strncmp(p->url,"http://127.0.0.1:",17) || !strncmp(p->url,"http://localhost:",17)) {
            char *end;
            long port=strtol(p->url+17,&end,10);
            if (port<1 || port>65535 || port==cfg->port || (*end && *end!='/')) return 1;
            cfg->upstream[i]=port;
        } else if (strncmp(p->url,"https://",8) || !p->url[8] || p->url[8]=='/') return 1;
    }
    return 0;
}

static int settings(CfPkgTomlValue *root, Config *cfg, const char *config) {
    // The catalog has its own validator and supports supervised workers.
    // The native [router] with [[router.backends]] stays in this process.
    CfPkgTomlValue *catalog=cfpkg_toml_table_get(root,"provider");
    if (catalog && catalog->kind==CFPKG_TOML_TABLE) {
        cfg->profile=PROFILE_CATALOG;
        return 0;
    }
    CfPkgTomlValue *chat=cfpkg_toml_table_get(root,"chat");
    if (chat) {
        size_t n;
        if (chat->kind!=CFPKG_TOML_TABLE || chat->as.table.count!=1) return 1;
        const char *system=cfpkg_toml_table_get_string(chat,"system",&n);
        if (!system || n>=sizeof(cfg->system) || strlen(system)!=n) return 1;
        strcpy(cfg->system,system);
    }
    CfPkgTomlValue *server = cfpkg_toml_table_get(root, "server");
    const char *families[]={NULL,"qwen3","gemma4","inkling"};
    for (int i=PROFILE_QWEN3;i<=PROFILE_INKLING;i++) {
        CfPkgTomlValue *table=cfpkg_toml_table_get(root,families[i]);
        if (table) {
            cfg->profile=i;
            if (checkpoint(table,cfg,config)) return 1;
            if (i!=PROFILE_INKLING && server) break;
            return root->as.table.count!=1+(chat!=NULL);
        }
    }
    CfPkgTomlValue *snapshot=cfpkg_toml_table_get(root,"snapshot");
    CfPkgTomlValue *model = cfpkg_toml_table_get(root, "qwen4");
    CfPkgTomlValue *local = cfpkg_toml_table_get(root,"local");
    cfg->workers=cfg->profile ? 1 : DEFAULT_WORKERS;
    CfPkgTomlValue *flash=cfpkg_toml_table_get(root,"flash");
    if (flash) cfg->workers=1;
    if ((snapshot || flash) && !server) {
        cfg->port=8183;
        cfg->idle=300;
        cfg->max_body=16777216;
    } else if (!server || server->kind != CFPKG_TOML_TABLE) return 1;
    CfPkgTomlValue *sampling=cfpkg_toml_table_get(root,"sampling");
    if (sampling) {
        if ((!local && !snapshot && !flash) || sampling->kind!=CFPKG_TOML_TABLE) return 1;
        const char *names[]={"temperature","top_p","top_k","seed"};
        int count=0;
        for (int i=0; i<4; i++) {
            CfPkgTomlValue *v=cfpkg_toml_table_get(sampling,names[i]);
            if (!v) continue;
            if (v->kind!=CFPKG_TOML_INTEGER && v->kind!=CFPKG_TOML_FLOAT) return 1;
            double x=v->kind==CFPKG_TOML_FLOAT ? v->as.real : (double)v->as.integer;
            if (set_sampling(&cfg->sampling,i,x)) return 1;
            count++;
        }
        if (count!=sampling->as.table.count) return 1;
    }
    if (root->as.table.count != 1+(server!=NULL)+(sampling!=NULL)+(chat!=NULL)) return 1;
    if (server) {
        CfPkgTomlValue *workers=cfpkg_toml_table_get(server,"workers");
        CfPkgTomlValue *warmup=cfpkg_toml_table_get(server,"warmup");
        if (server->as.table.count != 3+(workers!=NULL)+(warmup!=NULL)) return 1;
        if (warmup && warmup->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->warmup=warmup && warmup->as.boolean;
        cfg->port = number(cfpkg_toml_table_get(server, "port"), 65535);
        if (workers) cfg->workers=number(workers,MAX_WORKERS);
        cfg->idle = number(cfpkg_toml_table_get(server, "idle_seconds"), 3600);
        cfg->max_body = number(cfpkg_toml_table_get(server, "max_body_bytes"), 67108864);
        if (!cfg->port || !cfg->workers || !cfg->idle || !cfg->max_body) return 1;
    }
    if (cfg->profile) return 0;
    CfPkgTomlValue *router=cfpkg_toml_table_get(root,"router");
    if (router) return providers(router,cfg);
    CfPkgTomlValue *gptoss=cfpkg_toml_table_get(root,"gptoss");
    if (flash) {
        if (flash->kind!=CFPKG_TOML_TABLE) return 1;
        cfg->flash=1;
        CfPkgTomlValue *context=cfpkg_toml_table_get(flash,"context");
        CfPkgTomlValue *thinking=cfpkg_toml_table_get(flash,"thinking");
        CfPkgTomlValue *memory=cfpkg_toml_table_get(flash,"memory_bytes");
        if (thinking && thinking->kind!=CFPKG_TOML_BOOL) return 1;
        if (memory && (memory->kind!=CFPKG_TOML_INTEGER || memory->as.integer<=0)) return 1;
        cfg->context=context ? number(context,Q_MAX_CONTEXT) : 0;
        cfg->thinking=thinking && thinking->as.boolean;
        cfg->memory_bytes=memory ? memory->as.integer : 32000000000L;
        int device=cfpkg_toml_table_get(flash,"device")!=NULL;
        size_t len;
        const char *name=cfpkg_toml_table_get_string(flash,"device",&len);
        if (device && (!name || len!=strlen(name))) return 1;
        if (!device || !strcmp(name,"cpu")) cfg->device=DEVICE_CPU;
        else if (!strcmp(name,"auto")) cfg->device=DEVICE_AUTO;
        else if (!strcmp(name,"cuda")) cfg->device=DEVICE_CUDA;
        else if (!strcmp(name,"hip")) cfg->device=DEVICE_HIP;
        else if (!strcmp(name,"metal")) cfg->device=DEVICE_METAL;
        else return 1;
        if (memory_option(flash,cfg,config) || (context && !cfg->context) ||
            flash->as.table.count!=1+device+(context!=NULL)+(thinking!=NULL)+(memory!=NULL)+cfg->learn_set+(cfg->learn_from[0]!=0))
            return 1;
        const char *w=cfpkg_toml_table_get_string(flash,"weights",&len);
        if (!w || !len || strlen(w)!=len || len>=sizeof(cfg->weights)) return 1;
        if (model_remote(w)) { strcpy(cfg->weights,w); return 0; }
        return file_path(flash,"weights",cfg->weights,config);
    }
    CfPkgTomlValue *source=snapshot ? snapshot : local ? local : gptoss;
    if (source && source->kind!=CFPKG_TOML_TABLE) return 1;
    int device=source && cfpkg_toml_table_get(source,"device")!=NULL;
    if (device) {
        size_t len;
        const char *name=cfpkg_toml_table_get_string(source,"device",&len);
        if (!name || len!=strlen(name)) return 1;
        if (!strcmp(name,"cuda")) cfg->device=DEVICE_CUDA;
        else if (!strcmp(name,"hip")) cfg->device=DEVICE_HIP;
        else if (gptoss && !strcmp(name,"auto")) cfg->device=DEVICE_AUTO;
        else if ((snapshot || gptoss) && !strcmp(name,"metal")) cfg->device=DEVICE_METAL;
        else if (local && !strcmp(name,"hybrid")) cfg->device=DEVICE_HYBRID;
        else if (gptoss || strcmp(name,"cpu")) return 1;
    }
    if (snapshot) {
        CfPkgTomlValue *threads=cfpkg_toml_table_get(snapshot,"threads");
        cfg->threads=threads ? number(threads,16) : 8;
        if (!cfg->threads) return 1;
        CfPkgTomlValue *context=cfpkg_toml_table_get(snapshot,"context");
        cfg->context=context ? number(context,Q_MAX_CONTEXT) : Q_CONTEXT;
        CfPkgTomlValue *dflash=cfpkg_toml_table_get(snapshot,"dflash");
        if (dflash && dflash->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->dflash=dflash && dflash->as.boolean;
        CfPkgTomlValue *budget=cfpkg_toml_table_get(snapshot,"draft_vocab");
        if (budget && (cfg->draft_vocab=number(budget,2147483647))<4096) return 1;
        CfPkgTomlValue *mass=cfpkg_toml_table_get(snapshot,"expert_mass");
        if (mass && (cfg->expert_mass=number(mass,99))<50) return 1;
        CfPkgTomlValue *tiles=cfpkg_toml_table_get(snapshot,"tensor_cores");
        if (tiles && tiles->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->tensor_cores=tiles && tiles->as.boolean;
        CfPkgTomlValue *wait=cfpkg_toml_table_get(snapshot,"cuda_blocking");
        if (wait && wait->kind!=CFPKG_TOML_BOOL) {
            size_t len;
            const char *mode=cfpkg_toml_table_get_string(snapshot,"cuda_blocking",&len);
            if (!mode || len!=4 || memcmp(mode,"auto",4)) return 1;
            cfg->cuda_blocking=-1;
        } else cfg->cuda_blocking=wait && wait->as.boolean;
        CfPkgTomlValue *mtp=cfpkg_toml_table_get(snapshot,"mtp");
        if (mtp && mtp->kind!=CFPKG_TOML_BOOL) return 1;
        cfg->mtp=mtp && mtp->as.boolean;
        if (cfg->mtp && cfg->dflash) return 1;
        if (memory_option(snapshot,cfg,config)) return 1;
        CfPkgTomlValue *drops=cfpkg_toml_table_get(snapshot,"drop_caps");
        if (drops) {
            size_t len;
            const char *s=cfpkg_toml_table_get_string(snapshot,"drop_caps",&len);
            if (!s || strlen(s)!=len || !(cfg->drop_caps=capability_drops(s,0))) return 1;
        }
        int keys=4+device+(drops!=NULL)+cfg->learn_set+(cfg->learn_from[0]!=0)+(threads!=NULL)+(context!=NULL)+(dflash!=NULL)+(mtp!=NULL)+
                 (wait!=NULL)+(budget!=NULL)+(mass!=NULL)+(tiles!=NULL);
        if (!cfg->context || snapshot->as.table.count!=keys) return 1;
        CfPkgTomlValue *token=cfpkg_toml_table_get(snapshot,"token");
        if (!token || token->kind!=CFPKG_TOML_INTEGER || token->as.integer<0 ||
            token->as.integer>=248320) return 1;
        cfg->snapshot=1;
        cfg->token=token->as.integer;
        return file_path(snapshot,"target",cfg->weights,config) ||
               file_path(snapshot,"draft",cfg->draft,config) ||
               file_path(snapshot,"tokenizer",cfg->tokenizer,config);
    }
    if (local) {
        if (local->as.table.count == 1+device) {
            if (file_path(local,"weights",cfg->weights,config)) return 1;
            const char *ext=strrchr(cfg->weights,'.');
            return !ext || strcmp(ext,".gguf");
        }
        if (local->as.table.count != 2+device) return 1;
        return file_path(local,"weights",cfg->weights,config) || file_path(local,"tokenizer",cfg->tokenizer,config);
    }
    if (gptoss) {
        if (gptoss->kind != CFPKG_TOML_TABLE ||
            file_path(gptoss,"weights",cfg->weights,config)) return 1;
        cfg->gptoss = 1;
        if (!device) cfg->device=DEVICE_AUTO;
        CfPkgTomlValue *ctx=cfpkg_toml_table_get(gptoss,"context");
        cfg->context=ctx ? number(ctx,131072) : 131072;
        if (!cfg->context) return 1;
        cfg->max_reasoning_tokens=-1;
        if (!cfpkg_toml_table_get(gptoss,"ollama_port")) {
            CfPkgTomlValue *cap=cfpkg_toml_table_get(gptoss,"max_reasoning_tokens");
            if (cap) {
                if (cap->kind!=CFPKG_TOML_INTEGER || cap->as.integer<0 ||
                    cap->as.integer>cfg->context) return 1;
                cfg->max_reasoning_tokens=(int)cap->as.integer;
            }
            size_t len=0;
            const char *level=cfpkg_toml_table_get_string(gptoss,"reasoning_effort",&len);
            if (level && (strlen(level)!=len || set_gpt_effort(cfg,level))) return 1;
            if (memory_option(gptoss,cfg,config)) return 1;
            return gptoss->as.table.count!=1+device+(ctx!=NULL)+(cap!=NULL)+(level!=NULL)+cfg->learn_set+(cfg->learn_from[0]!=0);
        }
        if (ctx || device || gptoss->as.table.count!=2) return 1;
        int port = number(cfpkg_toml_table_get(gptoss,"ollama_port"),65535);
        if (!port || port == cfg->port) return 1;
        cfg->upstream[0] = port;
        cfg->count = 1;
        return 0;
    }
    if (!model) {
        model=cfpkg_toml_table_get(root,"strata");
        cfg->strata=model!=NULL;
    }
    if (!model) {
        model=cfpkg_toml_table_get(root,"ollama");
        cfg->ollama=model!=NULL;
    }
    if (!model || model->kind != CFPKG_TOML_TABLE || model->as.table.count != 1) return 1;
    CfPkgTomlValue *ports = cfpkg_toml_table_get(model, "upstream_ports");
    if (!ports || ports->kind != CFPKG_TOML_ARRAY || !ports->as.array.count || ports->as.array.count > 16) return 1;
    cfg->count = (int)ports->as.array.count;
    for (int i = 0; i < cfg->count; i++) {
        int port = number(ports->as.array.items[i], 65535);
        if (!port || port == cfg->port) return 1;
        cfg->upstream[i] = port;
    }
    return 0;
}

static int read_toml(const char *file,CfPkgTomlValue **root,FILE *diagnostic) {
    char text[16384];
    FILE *f = fopen(file, "rb");
    if (!f) { if (diagnostic) perror(file); return 1; }
    size_t n = fread(text, 1, sizeof(text), f);
    int bad = ferror(f) || n == sizeof(text);
    fclose(f);
    if (bad) { if (diagnostic) fprintf(diagnostic,"Cannot read configuration or file exceeds 16383 bytes\n"); return 1; }
    CfPkgTomlError error;
    if (cfpkg_toml_parse_config(text, n, root, &error)) {
        if (diagnostic) fprintf(diagnostic,"%s line %d: %s\n", file, error.line, error.message);
        return 1;
    }
    return 0;
}

// Expand numeric defaults before explicit options so the two trainers
// share one profile and use their usual command line range checks.
int read_diffusion_profile(const char *file,DiffProfile *profile) {
    CfPkgTomlValue *root;
    if (read_toml(file,&root,stderr)) return 1;
    CfPkgTomlValue *table=cfpkg_toml_table_get(root,"diffusion");
    int bad=1;
    if (root->as.table.count!=1 || !table || table->kind!=CFPKG_TOML_TABLE ||
        file_path(table,"output",profile->output,file) || *profile->output=='-') goto done;
    profile->count=0;
    for (int i=0;i<table->as.table.count;i++) {
        const CfPkgTomlEntry *e=table->as.table.entries+i;
        const CfPkgTomlValue *v=e->value;
        const char *names[]={"dim","layers","length","batch","steps","seed","lr"};
        if (strlen(e->key)!=e->key_len) goto done;
        if (!strcmp(e->key,"output")) continue;
        int j=0;
        while (j<7 && strcmp(e->key,names[j])) j++;
        if (j==7 || profile->count>=7) goto done;
        int k=profile->count++;
        snprintf(profile->flags[k],16,j==2 ? "-n" : "--%s",names[j]);
        if (v->kind==CFPKG_TOML_INTEGER)
            snprintf(profile->values[k],32,"%lld",(long long)v->as.integer);
        else if (j==6 && v->kind==CFPKG_TOML_FLOAT)
            snprintf(profile->values[k],32,"%.17g",v->as.real);
        else goto done;
    }
    bad=0;
done:
    cfpkg_toml_free(root);
    if (bad) fprintf(stderr,"Invalid [diffusion] training profile %s\n",file);
    return bad;
}

static int parse_config(const char *file,Config *cfg,FILE *diagnostic) {
    CfPkgTomlValue *root;
    if (read_toml(file,&root,diagnostic)) return 1;
    int rc = settings(root, cfg, file);
    if (rc && diagnostic) fprintf(diagnostic,"Invalid settings in %s. Expected [qwen3], [gemma4], [inkling], [snapshot] or [server] with [router], [local], [gptoss], [strata], [qwen4] or [ollama]\n", file);
    cfpkg_toml_free(root);
    return rc;
}

int read_config(const char *file,Config *cfg) {
    return parse_config(file,cfg,cli_json ? stderr : stdout);
}

// Discovery scans directories containing unrelated TOML documents.
int read_model_profile(const char *file,Config *cfg) {
    return parse_config(file,cfg,NULL) || !*cfg->weights;
}
