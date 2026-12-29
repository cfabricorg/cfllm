// One bounded, synchronous relay per worker. No model or response buffering.
#include "config.h"
#include "providers.h"
#include "systemone.h"
#include "pull.h"
#include "models/gguf.h"
#include "models/fsession.h"
#include "models/gemma4.h"
#include "models/g4profile.h"
#include "train/tune.h"
#include "train/chat.h"
#include "train/qwen3.h"
#include "train/q3tune.h"
#include "models/qwen3.h"
#include "timing.h"
#include "vocab.h"
#include "models/gptoss.h"
#include "models/inkling.h"
#include "models/gptrun.h"
#include "local.h"
#include "guide.h"
#include "kernels/hip.h"
#include "kernels/linear.h"
#include "models/formats.h"
#include "models/qgenerate.h"
#include "models/qtoken.h"
#include "models/safetensors.h"
#include <stdio.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <unistd.h>

extern int inkling_launch(const char *,int,const char *,int,int,int,int,int);
extern int qwen4_chat(char *, int);
extern int cf_route(int sequence, int count);
static Config cfg;
static int ink_context;
static int decision_bridge;
static int (*metal_chat)(int,const char *,int,Guide *);
static int (*metal_warmup)(void);
static int (*metal_decision)(const char *,Guide *);
static int (*prepare_next)(void);
static int (*keep_warm)(int);

static int metal_open(int warmup,int rows) {
    void *lib=dlopen("build/gptoss.dylib",RTLD_NOW);
    if (!lib) { fprintf(stderr,"Cannot load GPT-OSS Metal backend (make metal): %s\n",dlerror()); return 1; }
    int (*init)(const char *,int (*)(int,const char *,int),int,int,int)=dlsym(lib,"gpt_metal_init");
    metal_chat=dlsym(lib,"gpt_metal_request");
    metal_warmup=dlsym(lib,"gpt_metal_warmup");
    metal_decision=dlsym(lib,"gpt_metal_decision");
    if (warmup) {
        prepare_next=dlsym(lib,"gpt_metal_prepare");
        keep_warm=dlsym(lib,"gpt_metal_keep_warm");
    }
    if (!init || !metal_chat || init(cfg.weights,send_all,quiet,cfg.context,rows)) {
        fprintf(stderr,"Cannot initialize GPT-OSS Metal. Check make fetch-gpt-oss and GPU access\n");
        return 1;
    }
    if (*cfg.reasoning_effort || cfg.max_reasoning_tokens>=0) {
        int (*configure)(const char *,int)=dlsym(lib,"gpt_metal_reasoning");
        if (!configure || configure(cfg.reasoning_effort,cfg.max_reasoning_tokens)) {
            fprintf(stderr,"Cannot configure GPT-OSS reasoning for this context\n");
            return 1;
        }
    }
    return 0;
}

// Warm shared weights and kernels before accepting requests. Use private
// generation state so the first real prompt always starts with an empty cache.
static int warm_model(int story_gpu) {
    if (metal_chat) return !metal_warmup || metal_warmup();
    if (cfg.gptoss) {
        int n=gpt_begin("Hi",0,1,&cfg.sampling);
        gpt_end();
        return n<0;
    }
    if (cfg.snapshot) {
        QGeneration g;
        Sampling greedy={0};
        int ids[Q_TILE]={0};
        int n=q_context<Q_TILE ? q_context : Q_TILE;
        if (q_warm_experts()) return 1;
        if (q_begin(&g,ids,n,0,2,&greedy,-1)<0) return 1;
        const char *piece;
        int rc=q_next(&g,&piece);
        if (rc>0) rc=q_next(&g,&piece);
        q_end(&g);
        return rc<0;
    }
    Story *s=calloc(1,sizeof(Story));
    if (!s) return 1;
    s->limit=2;
    if (story_gpu) s->cuda=cuda_story_open();
    int bad=(story_gpu && !s->cuda) || stories_begin(s,"")<0;
    char piece[8];
    if (!bad) {
        int rc=stories_next(s,piece);
        if (rc>0) rc=stories_next(s,piece);
        bad=rc<0;
    }
    cuda_story_close(s->cuda);
    free(s);
    return bad;
}

static int listener;
static FlashEngine flash_engine;
static FlashSession flash_workers[MAX_WORKERS];
static _Thread_local FlashSession *flash_session;
static pthread_mutex_t route_lock = PTHREAD_MUTEX_INITIALIZER;
static int sequence;

static int choose_port(void) {
    pthread_mutex_lock(&route_lock);
    int index = cf_route(sequence, cfg.count);
    sequence = (index + 1) % cfg.count;
    pthread_mutex_unlock(&route_lock);
    return cfg.upstream[index];
}

static int local_socket(int port, int server) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (server) {
        int on = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
        if (!bind(fd, (struct sockaddr *)&addr, sizeof(addr))) return fd;
    } else if (!connect(fd, (struct sockaddr *)&addr, sizeof(addr))) return fd;
    close(fd);
    return -1;
}

static void timeout(int fd) {
    struct timeval t;
    t.tv_sec = cfg.idle;
    t.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof(t));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t));
}

int send_all(int fd, const char *data, int n) {
    while (n > 0) {
        int sent = send(fd, data, n, MSG_NOSIGNAL);
        if (sent <= 0) return -1;
        data += sent;
        n -= sent;
    }
    return 0;
}

void fail(int fd, int code, const char *message) {
    char buf[512];
    int n = snprintf(buf, sizeof(buf), "HTTP/1.1 %d Error\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"error\":{\"message\":\"%s\"}}\n", code, message);
    send_all(fd, buf, n);
}

static int body_length(char *line) {
    int length = -1;
    while (*line) {
        char *end = strstr(line, "\r\n");
        if (!end) return -1;
        *end = 0;
        if (!strncasecmp(line, "Transfer-Encoding:", 18)) return -1;
        if (!strncasecmp(line, "Content-Length:", 15)) {
            if (length >= 0) return -1;
            char *v = line + 15;
            while (*v == ' ' || *v == '\t') v++;
            if (!*v) return -1;
            length = 0;
            while (*v) {
                if (*v < '0' || *v > '9') return -1;
                length = length * 10 + *v - '0';
                if (length > cfg.max_body) return -2;
                v++;
            }
        }
        line = end + 2;
    }
    return length < 0 ? 0 : length;
}

// Preserve upstream HTTP status, chunk framing and SSE byte boundaries.
// A client hangup releases the upstream connection, even during prefill.
static void relay(int client, int upstream, Usage *usage) {
    struct pollfd pair[2];
    pair[0].fd = upstream;
    pair[0].events = POLLIN;
    pair[1].fd = client;
    pair[1].events = POLLIN;
    char data[16384];
    int started = 0;
    for (;;) {
        int ready = poll(pair, 2, cfg.idle * 1000);
        if (ready <= 0) {
            if (!started) fail(client, 504, "Upstream timed out");
            return;
        }
        if (pair[1].revents) return;
        int n = recv(upstream, data, sizeof(data), 0);
        if (n <= 0) {
            if (!started) fail(client, 502, "Upstream closed");
            return;
        }
        started = 1;
        if (send_all(client, data, n)) return;
        if (usage) observe_usage(usage,data,n);
    }
}

static void serve(int client, Story *state) {
    char buf[16385];
    int used = 0;
    char *end = NULL;
    timeout(client);
    while (!end) {
        if (used == 16384) { fail(client, 431, "Headers too large"); return; }
        int n = recv(client, buf + used, 16384 - used, 0);
        if (n <= 0) return;
        used += n;
        buf[used] = 0;
        end = strstr(buf, "\r\n\r\n");
    }
    int offset = end + 4 - buf;
    end[2] = 0;
    char *first = strstr(buf, "\r\n");
    *first = 0;
    if (!strcmp(buf, "GET /health HTTP/1.1")) {
        const char *ok = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{\"gateway\":\"ready\"}\n";
        send_all(client, ok, strlen(ok));
        return;
    }
    int metrics=cfg.strategy && !strcmp(buf,"GET /v1/router/stats HTTP/1.1");
    int gemma=cfg.profile==PROFILE_GEMMA4;
    int local=!cfg.count;
    int tags=(cfg.ollama || local) && !strcmp(buf,"GET /api/tags HTTP/1.1");
    int show=(cfg.ollama || local) && !strcmp(buf,"POST /api/show HTTP/1.1");
    int decision=!strcmp(buf,"POST /v1/systemone HTTP/1.1");
    int get = metrics || tags || !strcmp(buf, "GET /v1/models HTTP/1.1");
    if (!get && !decision && !show && strcmp(buf, "POST /v1/chat/completions HTTP/1.1") &&
        strcmp(buf, "POST /v1/completions HTTP/1.1") && strcmp(buf, "POST /v1/responses HTTP/1.1")) {
        fail(client, 404, "Unknown route");
        return;
    }
    int length = body_length(first + 2);
    if (length == -2) { fail(client, 413, "Request too large"); return; }
    if (length < 0 || (get && length) || (!get && !length) || used-offset > length) {
        fail(client, 400, "Invalid request length");
        return;
    }
    if (cfg.strategy && get) { providers_list(client,&cfg,metrics); return; }
    int qwen3=cfg.profile==PROFILE_QWEN3;
    int model=cfg.flash ? LOCAL_FLASH : ink_context ? LOCAL_INK : qwen3 ? LOCAL_QWEN3 : gemma ? LOCAL_GEMMA4 : cfg.gptoss ? LOCAL_GPT : cfg.snapshot ? LOCAL_QWEN : LOCAL_STORY;
    LocalScorer scorer={model,client,cfg.flash ? (void *)flash_session : (void *)state,metal_decision};
    DecisionBackend backend={
        .name=local_name(model),.alias=gemma ? "gemma4" : NULL,
        .format=ink_context ? "strata" : qwen3 || cfg.snapshot ? "safetensors" :
                model==LOCAL_STORY && !strstr(cfg.weights,".gguf") ? "bin" : "gguf",
        .context=&scorer,.score=local_decision,.finish=gemma ? g4_profile_flush : NULL
    };
    if (local && tags) { systemone_reply(client,NULL,0,0,&backend); return; }
    if (local && get) {
        char models[384];
        int length=snprintf(models,sizeof(models),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"cfllm\","
            "\"capabilities\":[\"completion\",\"tools\",\"decision\"],\"max_model_len\":%d}]}\n",backend.name,
            ink_context ? ink_context : qwen3 ? Q3_CONTEXT : gemma ? cfg.context : cfg.gptoss || cfg.flash ? cfg.context : cfg.snapshot ? q_context : 512);
        if (length>0 && (size_t)length<sizeof(models)) send_all(client,models,length);
        else fail(client,500,"Cannot format model list");
        return;
    }
    char *chat = NULL;
    int have = used-offset;
    int is_chat = !strcmp(buf, "POST /v1/chat/completions HTTP/1.1");
    if (cfg.strategy && !is_chat && !decision) { fail(client,404,"Router supports chat and System One"); return; }
    if (local || cfg.strategy || (decision && decision_bridge) || (is_chat && !cfg.gptoss && !cfg.strata && !cfg.ollama)) {
        chat = malloc(length+65);
        if (!chat) { fail(client, 503, "Request memory unavailable"); return; }
        memcpy(chat, buf+offset, have);
        while (have < length) {
            int n = recv(client, chat+have, length-have, 0);
            if (n <= 0) { free(chat); return; }
            have += n;
        }
        chat[length] = 0;
        if (decision && decision_bridge) {
            provider_decision(client,choose_port(),cfg.idle,chat,length);
            free(chat);
            return;
        }
        if (local && (decision || show)) {
            if (metal_chat && !metal_decision) fail(client,503,"Run make metal to update the GPT-OSS backend");
            else systemone_reply(client,chat,length,show,&backend);
            free(chat);
            return;
        }
        if (cfg.strategy) {
            providers_request(client,&cfg,chat,length,decision);
            free(chat);
            return;
        }
        if (local) {
            Sampling sampling=cfg.sampling;
            const char *error=memchr(chat,0,length) ? "Invalid JSON body" : NULL;
            int dialect=ink_context ? GUIDE_INKLING : qwen3 ? GUIDE_QWEN3 : cfg.snapshot ? GUIDE_QWEN4 : GUIDE_STANDARD;
            if (!error && is_chat && !gemma) error=guide_prepare(&sampling.guide,&chat,state!=NULL,dialect);
            // Consume the bounded POST body before closing so a late body packet
            // cannot reset the connection while the client reads the 404.
            if (!is_chat && (cfg.gptoss || gemma || qwen3))
                fail(client,404,qwen3 ? "Qwen3 supports chat completions" :
                     gemma ? "Gemma 4 supports chat completions" : "GPT-OSS supports chat completions");
            else if (!strcmp(buf,"POST /v1/responses HTTP/1.1"))
                fail(client,404,"Local model supports completions and chat completions");
            else if (error) fail(client,400,error);
            else if (ink_context) ink_reply(client,chat,is_chat,ink_context,&sampling);
            else if (cfg.flash) flash_reply(client,flash_session,chat,is_chat,cfg.thinking,&sampling);
            else if (metal_chat) {
                int rc=metal_chat(client,chat,0,sampling.guide);
                if (rc==404) fail(client,404,"Model not available. This server provides gpt-oss:20b. Check the chat and tool agent models.");
                else if (rc) fail(client,rc,rc==400 ? "Invalid GPT-OSS messages, sampling options or context length" : "Metal decode failed");
            }
            else local_reply(client,state,chat,is_chat,&sampling,model);
            guide_free(sampling.guide);
            free(chat);
            return;
        }
        length = qwen4_chat(chat, length);
        if (length < 0) {
            free(chat);
            fail(client, 400, "Invalid Qwen4 chat body or conflicting reasoning settings");
            return;
        }
        have = length;
    }
    int port = choose_port();
    double start=seconds();
    int upstream = local_socket(port, 0);
    if (upstream < 0) {
        free(chat);
        fail(client, 502, (cfg.gptoss || cfg.ollama) ? "Ollama upstream unavailable" : cfg.strata ? "Strata upstream unavailable" : "Qwen4 upstream unavailable");
        return;
    }
    timeout(upstream);
    char header[512];
    int h = snprintf(header, sizeof(header), "%s\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n", buf, port, length);
    int failed = send_all(upstream, header, h) || send_all(upstream, chat ? chat : buf+offset, have);
    free(chat);
    if (!failed) {
        while (have < length) {
            int want = length-have;
            int n = recv(client, buf, want > 16384 ? 16384 : want, 0);
            if (n <= 0 || send_all(upstream, buf, n)) break;
            have += n;
        }
        if (have == length) {
            Usage usage;
            usage.used=0;
            usage.generated=-1;
            int measure=!get && !show && !decision && !quiet;
            relay(client,upstream,measure ? &usage : NULL);
            if (decision && !quiet) fprintf(stderr,"System One upstream elapsed_ms=%.2f\n",1000*(seconds()-start));
            if (measure) {
                observe_usage(&usage,"\n",1);
                if (usage.generated>=0) report_rate("upstream",start,usage.generated);
                else fprintf(stderr,"upstream: tok/s unavailable without usage counts\n");
            }
        }
    }
    close(upstream);
}

// The socket stays bound but unavailable until all private workspaces
// are ready. No startup synchronization is needed on the request path.
static void worker_ready(void) {
    static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
    static pthread_cond_t ready=PTHREAD_COND_INITIALIZER;
    static int count;
    pthread_mutex_lock(&lock);
    if (++count==cfg.workers) {
        if (listen(listener,2*cfg.workers)) { perror("listen"); exit(1); }
        if (!quiet) printf("CFLLM listening on http://127.0.0.1:%d/v1 (%d workers)\n",cfg.port,cfg.workers);
        fflush(stdout);
        pthread_cond_broadcast(&ready);
    }
    while (count<cfg.workers) pthread_cond_wait(&ready,&lock);
    pthread_mutex_unlock(&lock);
}

static void *worker(void *gpu) {
    if (cfg.snapshot) {
        if (q_worker_start()) exit(1);
        q_threads(cfg.threads);
    }
    if (cfg.flash) {
        flash_session=gpu;
        if (fs_bind(flash_session)) exit(1);
    }
    int story=!ink_context && !cfg.flash && !cfg.count && !cfg.snapshot && !cfg.gptoss && !cfg.profile;
    Story *state = story ? calloc(1,sizeof(Story)) : NULL;
    if (story && !state) exit(1);
    if (state && gpu) {
        state->cuda=cuda_story_open();
        if (!state->cuda) exit(1);
    }
    worker_ready();
    for (;;) {
        // A residency request expires quickly on an idle Metal queue.
        // Sleep on the listener and stop refreshing after the idle timeout.
        if (keep_warm) {
            struct pollfd ready={listener,POLLIN,0};
            while (poll(&ready,1,500)==0 && keep_warm(cfg.idle)) {}
        }
        int client = accept(listener, NULL, NULL);
        if (client < 0) { sleep(1); continue; }
        serve(client,state);
        close(client);
        // Only a single-worker backend may prepare its live cache here.
        // Finish the response first and yield between tiles to queued clients.
        if (prepare_next) {
            struct pollfd ready={listener,POLLIN,0};
            while (poll(&ready,1,0)==0 && prepare_next()) {}
        }
    }
    return NULL;
}

int ink_listen(int port,int context) {
    ink_context=context;
    cfg.port=port;
    cfg.workers=1;
    cfg.idle=600;
    cfg.max_body=16777216;
    listener=local_socket(port,1);
    if (listener<0) { perror("bind"); return 1; }
    worker(NULL);
    return 0;
}

static int start_server(int story_gpu) {
    // Keep raw relay support on installations without libcurl.
    if (cfg.count && !cfg.strategy) decision_bridge=!providers_init();
    if (cfg.strategy && providers_init()) {
        fprintf(stderr,"Cannot initialize libcurl for the provider router\n");
        return 1;
    }
    listener=local_socket(cfg.port,1);
    if (listener<0) { perror("bind"); return 1; }
    // In hybrid mode the main thread owns the GPU and its peers run on CPU.
    void *gpu=cfg.flash ? (void *)flash_workers : story_gpu ? &cfg : NULL;
    // Qwen4 has large per-layer activation arrays on the decoder stack.
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) return 1;
    if (cfg.snapshot && pthread_attr_setstacksize(&attr,8*1024*1024)) return 1;
    for (int i = 1; i < cfg.workers; i++) {
        pthread_t id;
        if (pthread_create(&id, &attr, worker, cfg.flash ? flash_workers+i : cfg.device==DEVICE_CUDA ? gpu : NULL)) return 1;
    }
    pthread_attr_destroy(&attr);
    worker(gpu);
    return 0;
}

// A driver library can be installed on a host with no accessible GPU.
// Probe actual device counts, and require the HIP plugin for Radeon.
static int auto_device(int gpt) {
    int count=0;
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    if (lib) {
        int (*init)(unsigned)=dlsym(lib,"cuInit");
        int (*devices)(int *)=dlsym(lib,"cuDeviceGetCount");
        int ok=init && devices && !init(0) && !devices(&count) && count>0;
        dlclose(lib);
        if (ok) return DEVICE_CUDA;
    }
    if (hip_plugin_present() && (lib=hip_library())) {
        int (*devices)(int *)=dlsym(lib,"hipGetDeviceCount");
        if (dlsym(lib,"cfllm_hip_linear_v4") && devices && !devices(&count) && count>0) return DEVICE_HIP;
    }
    return gpt ? DEVICE_METAL : DEVICE_CPU;
}

static int serve_flash(const char *path,int warmup) {
    if (fs_load(&flash_engine,path,cfg.context,cfg.device,cfg.memory_bytes,cfg.workers)) return 1;
    int n=0,rc=1;
    while (n<cfg.workers) {
        FlashSession *q=flash_workers+n;
        if (fs_allocate(q,&flash_engine,cfg.context,n ? flash_workers : NULL)) goto done;
        n++;
        if (warmup) {
            if (fs_bind(q)) goto done;
            int k=ft_prompt(flash_engine.tokens,"Hi",0,q->prompt,cfg.context);
            if (k<1 || fs_begin(q,k,&cfg.sampling,-1)) goto done;
        }
    }
    if (!quiet) fprintf(stderr,"%s Flash server on %s, estimated %ld bytes for %d worker(s)\n",
        flash_engine.model.shape->name,flash_engine.backend,flash_engine.estimate,n);
    rc=start_server(0);
done:
    while (n>0) fs_free(flash_workers+--n);
    fs_unload(&flash_engine);
    return rc;
}

static void show_usage(void) {
    puts("cfllm [options] [-p PORT] [-j COUNT] [config.toml | model.gguf]\n"
         "cfllm [options] [-n COUNT] run MODEL PROMPT\n"
         "cfllm inkling [--cpu|--hip|--cuda] [-n COUNT] MODEL PROMPT\n"
         "cfllm inkling [--cpu|--hip|--cuda] --port PORT MODEL\n"
         "cfllm pull --list          Show model shortcuts, sizes and cache paths\n"
         "cfllm pull URL|SHORTCUT [--sha256 HEX]\n"
         "cfllm pull OWNER/REPO[@REV] FILE [--sha256 HEX]\n"
         "cfllm compact GEMMA PROFILE NEW.gguf WIDTH [channels|blocks] [--distill REPLAY]\n"
         "cfllm quantize MODEL NEW.gguf|--dry-run [q4_k|q6_k]\n"
         "cfllm inspect MODEL\n"
         "cfllm run gemma4:31b [--chat FILE | --chat-stream FILE | USER]\n"
         "cfllm [options] run etc/gpu/qwen3.toml [--chat FILE | --chat-stream FILE | USER]\n"
         "cfllm inspect qwen3 MODEL_DIR\n"
         "cfllm run qwen3 MODEL_DIR [--cpu|--cuda|--hip] [--learn|--no-learn] [--learn-from FILE] [-q] [--adapter FILE] [--threads N] [-n COUNT] [--raw TEXT | --chat FILE | --chat-stream FILE | USER]\n"
         "cfllm distill MODEL PROMPTS.jsonl NEW.jsonl [-p PORT] [-n COUNT]\n"
         "  Collect private training pairs from a local chat teacher (default port 8181, 256 tokens)\n"
         "cfllm split INPUT.jsonl NEW_TRAIN NEW_DEV [--percent N] [--seed N]\n"
         "cfllm merge INPUT.jsonl ...\n"
         "cfllm prepare stories INPUT.jsonl [--profile PROFILE]\n"
         "cfllm prepare qwen3 TOKENIZER_DIR INPUT.jsonl [--tokens|--prompt]\n"
         "cfllm eval qwen3 MODEL_DIR DATA.jsonl [--adapter FILE] [--threads N] [--cuda]\n"
         "cfllm tune qwen3 MODEL_DIR TRAIN.jsonl NEW_ADAPTER [--cuda] [--epochs N] [--threads N] [--eval FILE] [--resume FILE]\n"
         "  [--lora head|qv]  CUDA supports head only. Q/V options: [--layers N] [--rank N] [--alpha F] [--lr F] [--accum N]\n"
         "cfllm tune PROFILE TRAIN.jsonl NEW_ADAPTER [--epochs N] [--eval FILE] [--resume FILE]\n"
         "\n"
         "MODEL accepts a path, GGUF HTTP(S) URL, GitHub file link or model shortcut.\n"
         "Use --cuda or --hip with inkling:sq15 or a local SQ15 .strata pack (Strata).\n"
         "Direct Flash GGUFs select CUDA, HIP or CPU automatically. Use --hip for Radeon.\n"
         "Options override the TOML profile.\n"
         "  --cpu, --cuda            Select local inference on the CPU or NVIDIA GPU\n"
         "  --adapter FILE           Apply a trained output adapter\n"
         "  --hip                    Select AMD HIP (make hip)\n"
         "  --metal                  Use Metal for GPT-OSS or Qwen4 index scoring\n"
         "  --hybrid                 Serve Stories on both with at least two workers\n"
         "  --warmup                 Run inference before the server starts listening\n"
         "  --no-warmup              Skip server warmup configured in TOML\n"
         "  --vocab N                Score at most N output rows (approximate below full size)\n"
         "  -p PORT                  Set the server port\n"
         "  -j COUNT                 Set server workers (1 to 64, default 4)\n"
         "  -n COUNT                 Limit generated tokens for run\n"
         "  --think, --no-think      Flash thinking mode where supported (default off)\n"
         "  --image FILE --mmproj FILE  One image and GLM-4.6V F16 projector (CUDA)\n"
         "  --memory-bytes N         Flash estimated memory limit (default 32000000000)\n"
         "  -q                       Silence timing reports\n"
         "  -h, --help               Show this help\n"
         "\n"
         "Native GPT-OSS defaults (requests may override these)\n"
         "  --effort LEVEL           low, medium, high, none or off\n"
         "  --max-reasoning-tokens N Limit reasoning before the answer (0 skips it)\n"
         "\n"
         "Gemma 4 and Qwen3 NVFP4 learning options\n"
         "  --learn                  Learn verified draft continuations in memory\n"
         "  --learn-from FILE        Qwen3, seed verified drafts from read-only chat JSONL\n"
         "  --learn=FILE             Gemma only, save private prompt, reply and tool IDs\n"
         "  --no-learn               Disable replay, overriding TOML and CFLLM_G4_LEARN\n"
         "\n"
         "Gemma 4 31B options\n"
         "  --mtp                    Require the draft model from cfllm pull gemma4:31b-assistant\n"
         "  --no-mtp                 Disable the assistant, keep greedy prompt lookup\n"
         "  --tensor-cores           Require FP16 inputs for batched projections\n"
         "  --no-tensor-cores        Use FP32 projections and single-token decoding\n"
         "\n"
         "Qwen4 generation options\n"
         "  --dflash, --no-dflash    Use or disable the matching DFlash2 checkpoint\n"
         "  --tensor-cores           Round selected CUDA projection inputs to BF16 (approximate)\n"
         "  --no-tensor-cores        Keep FP32 projection inputs\n"
         "  --draft-vocab N          Limit only the DFlash2 proposal head (minimum 4096)\n"
         "  --mtp, --no-mtp          Use or disable MTP on the full target\n"
         "  --expert-mass P          Retain 50 to 99 percent of top-eight mass (approximate)\n"
         "  --no-expert-mass         Use all eight experts");
    printf("  -c, --context COUNT      Set 1 to %d tokens (default %d)\n",Q_MAX_CONTEXT,Q_CONTEXT);
    puts("\nChoose one draft method for greedy generation.\n"
         "  cfllm --cuda --dflash -p 9999 etc/qwen4-exuo.toml\n"
         "  cfllm --cuda --mtp -n 32 run etc/qwen4.toml 'def fibonacci(n):'");
    puts("\nEnvironment variables\n"
         "  Shared speculative decoding (Qwen3, Qwen4 and GPT-OSS CPU/GPU paths)\n"
         "    CFLLM_NO_DRAFT=1         Disable shared speculative decoding\n"
         "    CFLLM_DRAFT_TRACE=1      Report draft positions and target matches to stderr\n"
         "\n"
         "  Gemma 4 (off by default)\n"
         "    CFLLM_G4_LEARN=:memory:  Learn draft continuations until exit\n"
         "    CFLLM_G4_LEARN=FILE      Learn drafts across runs. Keep FILE private\n"
         "                             It stores prompt, reply and tool token IDs\n"
         "    CFLLM_G4_PROFILE=FILE    Accumulate channel activity and token counts\n"
         "    CFLLM_G4_ADAPT=1         Adjust CUDA assistant drafts in memory from target corrections\n"
         "    CFLLM_G4_TRACE=1         Log draft matches and pass timings to stderr\n"
         "\n"
         "  GLM-4.7-Flash on CUDA\n"
         "    CFLLM_FLASH_NO_DRAFT=1   Disable greedy prompt lookup verification\n"
         "    CFLLM_FLASH_TRACE=1      Log lookup positions, matches and verification time to stderr\n"
         "\n"
         "  CUDA and HIP\n"
         "    CFLLM_CUDA_STAGED=1      Force staged CUDA for Gemma 4, Qwen4 and Flash\n"
         "    CFLLM_CUDA_ROUTE=1       Run Qwen4 routing and shared activations on CUDA\n"
         "    CFLLM_DISABLE_TILE_PROFILE=1  Ignore the offline Qwen4 CUDA tile profile\n"
         "    CFLLM_HIP_LIBRARY=FILE   Override the build/project.so HIP plugin\n"
         "    CFLLM_GPU_KV=0           Disable GPU mirrors of the host KV cache\n"
         "    CFLLM_GPU_KV_MIB=N       Mirror budget in MiB. Disabled if zero or\n"
         "                             above one quarter of free VRAM\n"
         "\n"
         "  GPT-OSS on Metal (any value enables these flags, unset to disable)\n"
         "    CFLLM_GPT_SERIAL         Disable batching, drafting and reply replay\n"
         "    CFLLM_GPT_NO_DRAFT       Disable drafting only\n"
         "    CFLLM_METAL_BENCH        Require exclusive access among CFLLM sessions\n"
         "    CFLLM_METAL_TRACE        Log Metal command and draft timings to stderr\n"
         "\n"
         "  Inkling with Strata\n"
         "    STRATA_DIR=DIR           Strata checkout directory\n"
         "    STRATA_PYTHON=FILE       Python interpreter for the Strata server\n"
         "    STRATA_INKLING=FILE      Inkling executable for the selected GPU\n"
         "    STRATA_INK_DFLASH2_FIXED=N  Fix the HIP DFlash2 draft window\n"
         "\n"
         "  Paths and router credentials\n"
         "    HOME                     Expand ~/ in TOML paths\n"
         "    PATH                     Find curl for downloads and python3 for Strata\n"
         "    Each router backend's key_env names its bearer token variable.");
}

int main(int argc, char **argv) {
    if (argc>1 && !strcmp(argv[1],"inkling")) return ink_main(argc,argv);
    if (argc>1 && !strcmp(argv[1],"compact")) {
        const char *replay=NULL;
        if (argc>=8 && !strcmp(argv[argc-2],"--distill")) {
            replay=argv[argc-1];
            argc-=2;
        }
        if ((argc!=6 && argc!=7) || (argc==7 && strcmp(argv[6],"channels") && strcmp(argv[6],"blocks"))) {
            fprintf(stderr,"Usage: cfllm compact GEMMA PROFILE NEW.gguf WIDTH [channels|blocks] [--distill REPLAY]\n");
            return 1;
        }
        char *end,cache[1024];
        long width=strtol(argv[5],&end,10);
        if (*end || width<=0 || width>=G4_FF || width%256) {
            fprintf(stderr,"Use a positive multiple of 256 below %d for WIDTH\n",G4_FF);
            return 1;
        }
        const char *path=model_path(argv[2],cache);
        return !path || g4_compact(path,argv[3],argv[4],width,argc==7 && !strcmp(argv[6],"blocks"),replay);
    }
    if (argc>1 && !strcmp(argv[1],"quantize")) {
        if (argc!=4 && argc!=5) {
            fprintf(stderr,"Usage: cfllm quantize MODEL NEW.gguf|--dry-run [q4_k|q6_k]\n");
            return 1;
        }
        char cache[1024];
        const char *path=model_path(argv[2],cache);
        return !path || gguf_quantize(path,!strcmp(argv[3],"--dry-run") ? NULL : argv[3],
                                      argc==5 ? argv[4] : "q4_k");
    }
    if (argc>1 && !strcmp(argv[1],"pull")) return pull_model(argc,argv);
    if (argc==4 && !strcmp(argv[1],"inspect") && !strcmp(argv[2],"qwen3")) return q3_inspect(argv[3]);
    // Qwen3 has its own adapter and chat parser. Move leading run options
    // behind the model directory while leaving the prompt untouched.
    int first=1;
    while (first<argc) {
        if (!strcmp(argv[first],"--cpu") || !strcmp(argv[first],"--cuda") ||
            !strcmp(argv[first],"--hip") || !strcmp(argv[first],"-q") ||
            !strcmp(argv[first],"--tensor-cores") || !strcmp(argv[first],"--no-tensor-cores") ||
            !strcmp(argv[first],"--learn") || !strcmp(argv[first],"--no-learn") ||
            !strncmp(argv[first],"--learn=",8)) first++;
        else if (!strcmp(argv[first],"-n") || !strcmp(argv[first],"--adapter") ||
                 !strcmp(argv[first],"--threads") || !strcmp(argv[first],"--learn-from")) first+=2;
        else break;
    }
    if (first+2<argc && !strcmp(argv[first],"run") && !strcmp(argv[first+1],"qwen3")) {
        char *command=argv[first], *model=argv[first+1], *dir=argv[first+2];
        memmove(argv+4,argv+1,(first-1)*sizeof(*argv));
        argv[1]=command; argv[2]=model; argv[3]=dir;
        return q3_run(argc,argv);
    }
    if (argc>=3 && !strcmp(argv[1],"eval") && !strcmp(argv[2],"qwen3")) return q3_eval(argc,argv);
    if (argc>=3 && !strcmp(argv[1],"tune") && !strcmp(argv[2],"qwen3")) return q3_tune(argc,argv);
    if (argc>1 && !strcmp(argv[1],"tune")) return tune(argc,argv);
    if (argc>1 && !strcmp(argv[1],"distill")) return distill_chat(argc,argv);
    if (argc>1 && !strcmp(argv[1],"split")) return split_training(argc,argv);
    if (argc>1 && !strcmp(argv[1],"merge")) return merge_training(argc,argv);
    if (argc>=4 && !strcmp(argv[1],"prepare") && !strcmp(argv[2],"stories")) {
        if (argc==4) return prepare_stories(argv[3],NULL);
        if (argc==6 && !strcmp(argv[4],"--profile")) return prepare_stories(argv[3],argv[5]);
        return 1;
    }
    if (argc>1 && !strcmp(argv[1],"prepare")) return prepare_qwen3(argc,argv);
    const char *adapter=NULL,*learn=NULL,*examples=NULL;
    cfg.sampling.top_p=1;
    cfg.sampling.seed=-1;
    int port=0, workers=0, limit=0, device=-1, context=0, vocab=0, draft_vocab=0;
    const char *effort=NULL;
    int reasoning_cap=-1;
    long flash_budget=0;
    const char *image=NULL,*projector=NULL;
    int thinking=-1;
    int args=1, dflash=-1, mtp=-1, expert_mass=-1, tensor_cores=-1, warmup=-1;
    for (int i=1; i<argc; i++) {
        if (!strcmp(argv[i],"-h") || !strcmp(argv[i],"--help")) {
            show_usage();
            return 0;
        }
        if (!strcmp(argv[i],"-q")) quiet=1;
        else if (!strcmp(argv[i],"--think") || !strcmp(argv[i],"--no-think")) {
            if (thinking>=0) { fprintf(stderr,"Specify one thinking mode\n"); return 1; }
            thinking=!strcmp(argv[i],"--think");
        } else if (!strcmp(argv[i],"--image") || !strcmp(argv[i],"--mmproj")) {
            const char **dest=!strcmp(argv[i],"--image") ? &image : &projector;
            if (*dest || !argv[++i] || !*argv[i]) {
                fprintf(stderr,"Specify one image and one projector path\n");
                return 1;
            }
            *dest=argv[i];
        } else if (!strcmp(argv[i],"--memory-bytes")) {
            const char *s=argv[++i];
            if (flash_budget || !s || !*s || strlen(s)>18 || strspn(s,"0123456789")!=strlen(s) ||
                !(flash_budget=strtol(s,NULL,10))) {
                fprintf(stderr,"Specify --memory-bytes once with a positive byte limit\n");
                return 1;
            }
        }
        else if (!strcmp(argv[i],"--adapter")) {
            if (adapter || !argv[++i]) { fprintf(stderr,"Specify --adapter once with a file\n"); return 1; }
            adapter=argv[i];
        } else if (!strcmp(argv[i],"--warmup") || !strcmp(argv[i],"--no-warmup")) {
            if (warmup>=0) { fprintf(stderr,"Specify one warmup override\n"); return 1; }
            warmup=!strcmp(argv[i],"--warmup");
        }
        else if (!strcmp(argv[i],"--effort")) {
            if (effort || !argv[++i]) {
                fprintf(stderr,"Specify --effort once with a reasoning level\n");
                return 1;
            }
            effort=argv[i];
        } else if (!strcmp(argv[i],"--max-reasoning-tokens")) {
            const char *s=argv[++i];
            if (reasoning_cap>=0 || !s || !*s || strlen(s)>6 || strspn(s,"0123456789")!=strlen(s) ||
                (reasoning_cap=atoi(s))>131072) {
                fprintf(stderr,"Specify --max-reasoning-tokens once with 0 to 131072 tokens\n");
                return 1;
            }
        }
        else if (!strcmp(argv[i],"--learn-from")) {
            if (examples || !argv[++i]) {
                fprintf(stderr,"Specify --learn-from once with a JSONL file\n");
                return 1;
            }
            examples=argv[i];
        }
        else if (!strcmp(argv[i],"--learn") || !strncmp(argv[i],"--learn=",8) ||
                 !strcmp(argv[i],"--no-learn")) {
            if (learn || (!strncmp(argv[i],"--learn=",8) && !argv[i][8])) {
                fprintf(stderr,"Specify one of --learn, --learn=FILE or --no-learn\n");
                return 1;
            }
            // Only an explicit filename opts in to storing prompt data on disk.
            learn=!strcmp(argv[i],"--no-learn") ? "" :
                  !strcmp(argv[i],"--learn") ? ":memory:" : argv[i]+8;
        }
        else if (!strcmp(argv[i],"--vocab") || !strcmp(argv[i],"--draft-vocab")) {
            const char *option=argv[i];
            int *budget=!strcmp(option,"--vocab") ? &vocab : &draft_vocab;
            const char *s=argv[++i];
            long n=s ? strtol(s,NULL,10) : 0;
            if (*budget || n<=0 || strspn(s,"0123456789")!=strlen(s)) {
                fprintf(stderr,"Specify %s once with a positive row limit\n",option);
                return 1;
            }
            *budget=n>2147483647 ? 2147483647 : (int)n;
        }
        else if (!strcmp(argv[i],"--mtp") || !strcmp(argv[i],"--no-mtp")) {
            if (mtp>=0) { fprintf(stderr,"Specify only one MTP override\n"); return 1; }
            mtp=!strcmp(argv[i],"--mtp");
        }
        else if (!strcmp(argv[i],"--dflash") || !strcmp(argv[i],"--no-dflash")) {
            if (dflash>=0) { fprintf(stderr,"Specify only one DFlash2 override\n"); return 1; }
            dflash=!strcmp(argv[i],"--dflash");
        }
        else if (!strcmp(argv[i],"--tensor-cores") || !strcmp(argv[i],"--no-tensor-cores")) {
            if (tensor_cores>=0) { fprintf(stderr,"Specify one Tensor Core override\n"); return 1; }
            tensor_cores=!strcmp(argv[i],"--tensor-cores");
        }
        else if (!strcmp(argv[i],"--expert-mass") || !strcmp(argv[i],"--no-expert-mass")) {
            if (expert_mass>=0) { fprintf(stderr,"Specify only one expert mass override\n"); return 1; }
            if (!strcmp(argv[i],"--no-expert-mass")) { expert_mass=0; continue; }
            const char *s=argv[++i];
            if (!s || strlen(s)!=2 || strspn(s,"0123456789")!=2 || (expert_mass=atoi(s))<50) {
                fprintf(stderr,"Specify --expert-mass with a percentage from 50 to 99\n");
                return 1;
            }
        } else if (!strcmp(argv[i],"--cpu") || !strcmp(argv[i],"--cuda") || !strcmp(argv[i],"--hip") || !strcmp(argv[i],"--metal") || !strcmp(argv[i],"--hybrid")) {
            if (device>=0) { fprintf(stderr,"Specify one device option\n"); return 1; }
            device=!strcmp(argv[i],"--cpu") ? DEVICE_CPU :
                   !strcmp(argv[i],"--hip") ? DEVICE_HIP :
                   !strcmp(argv[i],"--metal") ? DEVICE_METAL :
                   !strcmp(argv[i],"--cuda") ? DEVICE_CUDA : DEVICE_HYBRID;
        } else if (!strcmp(argv[i],"-c") || !strcmp(argv[i],"--context")) {
            const char *s=argv[++i];
            if (context || !s || !*s || strlen(s)>7 || strspn(s,"0123456789")!=strlen(s) ||
                (context=atoi(s))<1 || context>Q_MAX_CONTEXT) {
                fprintf(stderr,"Specify -c or --context once with 1 to %d tokens\n",Q_MAX_CONTEXT);
                return 1;
            }
        } else if (!strcmp(argv[i],"-n")) {
            const char *s=argv[++i];
            if (limit || !s || !*s || strlen(s)>7 || strspn(s,"0123456789")!=strlen(s) ||
                (limit=atoi(s))<1 || limit>Q_MAX_CONTEXT) {
                fprintf(stderr,"-n requires an output limit from 1 to %d\n",Q_MAX_CONTEXT);
                return 1;
            }
        } else if (!strcmp(argv[i],"-j")) {
            const char *s=argv[++i];
            if (workers || !s || !*s || strlen(s)>2 || strspn(s,"0123456789")!=strlen(s) ||
                (workers=atoi(s))<1 || workers>MAX_WORKERS) {
                fprintf(stderr,"Specify -j once with 1 to %d workers\n",MAX_WORKERS);
                return 1;
            }
        } else if (!strcmp(argv[i],"-p")) {
            const char *s = argv[++i];
            if (port || !s || !*s || strlen(s)>5 || strspn(s,"0123456789")!=strlen(s) ||
                (port=atoi(s))<1 || port>65535) {
                puts("Specify -p once with a port from 1 to 65535");
                return 1;
            }
        } else {
            argv[args++]=argv[i];
            // Preserve a literal prompt such as "-q".
            if (args==3 && !strcmp(argv[1],"run") && i+1<argc) argv[args++]=argv[++i];
        }
    }
    int chat_mode=0;
    if (args==5 && !strcmp(argv[1],"run") &&
        (!strcmp(argv[3],"--chat") || !strcmp(argv[3],"--chat-stream"))) {
        chat_mode=!strcmp(argv[3],"--chat-stream") ? 2 : 1;
        argv[3]=argv[4];
        args--;
    }
    argc=args;
    int run = argc == 4 && !strcmp(argv[1],"run");
    int inspect = argc == 3 && !strcmp(argv[1],"inspect");
    if (adapter && inspect) { fprintf(stderr,"--adapter requires generation\n"); return 1; }
    if ((limit && !run) || ((port || workers) && (run || inspect)) || (!run && !inspect && argc > 2)) {
        show_usage();
        return 1;
    }
    if (warmup>=0 && (inspect || run)) { fprintf(stderr,"Warmup options require a server\n"); return 1; }
    if (inspect && learn) { fprintf(stderr,"--learn requires Gemma 4 or Qwen3 NVFP4 generation\n"); return 1; }
    if (inspect && vocab) { fprintf(stderr,"--vocab requires local generation\n"); return 1; }
    if (inspect && expert_mass>=0) { fprintf(stderr,"Expert routing overrides require generation\n"); return 1; }
    if (inspect && device>=0) { fprintf(stderr,"Device selection requires generation\n"); return 1; }
    const char *path = run || inspect ? argv[2] : argc == 2 ? argv[1] : "etc/cfllm.toml";
    char cache[1024];
    if ((run || inspect) && !(path=model_path(path,cache))) return 1;
    char projector_path[1024];
    if (image || projector) {
        GgufInfo probe;
        if (!image || !projector || !run || device!=DEVICE_CUDA || !gguf_magic(path) ||
            gguf_probe(path,&probe,0) || strcmp(probe.arch,"glm4") || !flash_candidate(&probe)) {
            fprintf(stderr,"Use --cuda --image FILE --mmproj FILE run with a GLM-4.6V-Flash GGUF\n");
            return 1;
        }
        projector=model_path(projector,projector_path);
        if (!projector) return 1;
    }
    if ((thinking>=0 || flash_budget) && (!strrchr(path,'.') || strcmp(strrchr(path,'.'),".toml"))) {
        GgufInfo probe;
        if (inspect || !gguf_magic(path) || gguf_probe(path,&probe,0) || !flash_candidate(&probe)) {
            fprintf(stderr,"Thinking and memory overrides require a Flash GGUF run or server\n");
            return 1;
        }
    }
    const char *ext = strrchr(path,'.');
    int packaged=!strcmp(path,"inkling:sq15");
    int inkling=packaged || (ext && !strcmp(ext,".strata"));
    int gguf=(ext && !strcmp(ext,".gguf")) || gguf_magic(path);
    int story_file=ext && (!strcmp(ext,".safetensors") || (run && !strcmp(ext,".bin")));
    int profile=!inkling && !gguf && !story_file;
    if (profile && read_config(path,&cfg)) return 1;
    if (examples && (inspect || cfg.profile!=PROFILE_QWEN3 || (learn && !*learn))) {
        fprintf(stderr,"--learn-from requires Qwen3 NVFP4 generation without --no-learn\n");
        return 1;
    }
    if (learn && !gguf && cfg.profile!=PROFILE_GEMMA4 && cfg.profile!=PROFILE_QWEN3) {
        fprintf(stderr,"--learn requires Gemma 4 or Qwen3 NVFP4 generation\n");
        return 1;
    }
    if (profile) {
        if (chat_mode && cfg.profile!=PROFILE_GEMMA4 && cfg.profile!=PROFILE_QWEN3) {
            fprintf(stderr,"Use a Qwen3 or Gemma 4 profile with --chat or --chat-stream\n");
            return 1;
        }
        if (cfg.profile && device<0) device=cfg.device;
        if (cfg.profile==PROFILE_QWEN3) {
            if ((device!=DEVICE_CPU && device!=DEVICE_HIP && device!=DEVICE_CUDA) ||
                context || vocab || draft_vocab || effort || reasoning_cap>=0 || mtp>=0 ||
                dflash>=0 || expert_mass>=0 || (inspect && tensor_cores>=0) || thinking>=0 || flash_budget) {
                fprintf(stderr,"Unsupported option for Qwen3 profile\n");
                return 1;
            }
            if (inspect) return q3_inspect(cfg.weights);
            if (tensor_cores==1 && device!=DEVICE_CUDA) {
                fprintf(stderr,"Qwen3 Tensor Cores require CUDA\n");
                return 1;
            }
            int tiles=device==DEVICE_CUDA && (tensor_cores<0 ? cfg.tensor_cores : tensor_cores);
            if (!examples && cfg.learn_from[0] && (!learn || *learn)) examples=cfg.learn_from;
            if (q3_learn(learn ? learn : cfg.learn,examples)) return 1;
            if (run) return q3_generate(cfg.weights,argv[3],device,limit ? limit : 128,
                                        cfg.threads,adapter,cfg.raw,chat_mode,tiles);
            if (workers) cfg.workers=workers;
            if (!cfg.port || cfg.workers!=1) {
                fprintf(stderr,"Qwen3 requires [server] with one worker\n");
                return 1;
            }
            if (port) cfg.port=port;
            if (q3_start(cfg.weights,device,cfg.threads,adapter,tiles)) return 1;
            const char *hello="{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            const char *piece;
            if ((warmup>=0 ? warmup : cfg.warmup) &&
                (q3_begin(NULL,hello,1,&cfg.sampling)<0 || q3_next(&piece)<0)) {
                fprintf(stderr,"Qwen3 warmup failed\n");
                return 1;
            }
            return start_server(0);
        }
        if (cfg.profile==PROFILE_GEMMA4) {
            if (!run && !inspect) {
                if (!cfg.port) { fprintf(stderr,"Use run or inspect, or add [server] to the Gemma 4 profile\n"); return 1; }
                if (workers) cfg.workers=workers;
                if (cfg.workers!=1) { fprintf(stderr,"Gemma 4 requires one worker\n"); return 1; }
                if (port) cfg.port=port;
            }
            if (!(path=model_path(cfg.weights,cache))) return 1;
            gguf=1;
        }
        if (cfg.profile==PROFILE_INKLING) {
            inkling=1;
            path=cfg.weights;
            if (!context) context=cfg.context;
            if (!port && !run && !inspect) port=cfg.port;
            if (dflash<0) dflash=cfg.dflash;
        }
    }
    if (chat_mode && !gguf) return 1;
    if (inkling) {
        if (workers || warmup>=0 || adapter || vocab || draft_vocab || effort ||
            reasoning_cap>=0 || mtp>=0 || expert_mass>=0 || tensor_cores>=0) {
            fprintf(stderr,"Inkling supports --cuda or --hip, -c, -n, -p and --dflash\n");
            return 1;
        }
        if (cfg.native_ink) {
            if (dflash>0 || thinking>=0 || flash_budget) {
                fprintf(stderr,"Native Inkling does not use a draft model or Flash options\n");
                return 1;
            }
            InkOptions opts={.device=device,.port=port,.context=context,.limit=limit ? limit : 32,
                             .threads=cfg.threads,.inspect=inspect};
            return ink_run(path,run ? argv[3] : NULL,&opts);
        }
        return inkling_launch(packaged ? NULL : path,device,run ? argv[3] : NULL,limit,context,port,dflash,inspect);
    }
    if (gguf) {
        GgufInfo info;
        if (gguf_probe(path,&info,0)) return 1;
        if ((chat_mode || learn || cfg.profile==PROFILE_GEMMA4) && strcmp(info.arch,"gemma4")) {
            fprintf(stderr,"Expected a Gemma 4 GGUF in %s\n",path);
            return 1;
        }
        if (inspect) {
            printf("architecture=%s GGUF v%u tensors=%ld metadata=%ld\n",
                   info.arch,info.version,info.tensors,info.keys);
            if (flash_candidate(&info)) return flash_inspect(path,context ? context : 8192);
            return 0;
        }
        int gpt=!strcmp(info.arch,"gptoss") || !strcmp(info.arch,"gpt-oss");
        if (device<0 && (flash_candidate(&info) || gpt || !strcmp(info.arch,"gemma4")))
            device=auto_device(gpt);
        if (!run && !cfg.profile) {
            cfg.port=port ? port : 8187;
            cfg.workers=workers ? workers : 1;
            cfg.max_body=8388608;
            cfg.idle=120;
            if (device>=0) cfg.device=device;
        }
        if (flash_candidate(&info)) {
            if ((device>DEVICE_CUDA && device!=DEVICE_HIP) || adapter || vocab || draft_vocab || effort || reasoning_cap>=0 ||
                mtp>=0 || dflash>=0 || expert_mass>=0 || tensor_cores>=0) {
                fprintf(stderr,"Unsupported option for Flash text generation\n");
                return 1;
            }
            if (!run) {
                cfg.flash=1;
                cfg.context=context ? context : 8192;
                cfg.memory_bytes=flash_budget;
                cfg.thinking=thinking>0;
                return serve_flash(path,warmup>0);
            }
            return flash_run(path,argv[3],limit ? limit : 64,context,thinking>0,flash_budget,device,image,projector,NULL);
        }
        if (!strcmp(info.arch,"gemma4")) {
            if (context>G4_CONTEXT) {
                fprintf(stderr,"Gemma 4 context limit is %d tokens\n",G4_CONTEXT);
                return 1;
            }
            if (context) cfg.context=context;
            if (!cfg.context) cfg.context=G4_DEFAULT;
            if (tensor_cores==1 && device!=DEVICE_CUDA) {
                fprintf(stderr,"Gemma Tensor Cores require --cuda\n");
                return 1;
            }
            g4_set_learn(learn ? learn : cfg.learn_set ? cfg.learn : NULL);
            g4_set_tensor_cores(tensor_cores);
            int cached=cfg.mtp && device==DEVICE_CUDA && tensor_cores!=0 &&
                       !access(GEMMA_ASSISTANT_PATH,F_OK);
            if (mtp==1 || (mtp<0 && (cfg.draft[0] || cached))) {
                if (device!=DEVICE_CUDA || tensor_cores==0) {
                    fprintf(stderr,"Gemma MTP requires CUDA Tensor Cores\n");
                    return 1;
                }
                if (!cfg.draft[0] && !cached && access(GEMMA_ASSISTANT_PATH,F_OK)) {
                    fprintf(stderr,"Run ./cfllm pull gemma4:31b-assistant before using --mtp\n");
                    return 1;
                }
                g4_set_assistant(cfg.draft[0] ? cfg.draft : GEMMA_ASSISTANT_PATH,
                                 mtp==1 || cfg.draft[0]);
            }
            if ((device>DEVICE_CUDA && device!=DEVICE_HIP) || adapter || vocab || draft_vocab || effort ||
                reasoning_cap>=0 || dflash>=0 || expert_mass>=0 ||
                thinking>=0 || flash_budget) {
                fprintf(stderr,"Gemma 4 31B supports --cpu, --cuda, --hip, -q, -c and -n for text generation\n");
                return 1;
            }
            if (chat_mode) return g4_chat_cli(path,argv[3],limit ? limit : 128,
                                            device<0 ? DEVICE_CPU : device,chat_mode==2,cfg.context);
            if (run) return g4_run(path,argv[3],limit ? limit : 64,device<0 ? DEVICE_CPU : device,cfg.context);
            if (cfg.workers!=1) { fprintf(stderr,"Gemma 4 requires one worker\n"); return 1; }
            cfg.profile=PROFILE_GEMMA4;
            cfg.device=device;
            if (g4_start(path,device,cfg.context)) return 1;
            const char *hello="{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            if ((warmup>=0 ? warmup : cfg.warmup) && g4_begin(hello,1)<0) {
                fprintf(stderr,"Gemma 4 warmup failed\n");
                return 1;
            }
            return start_server(0);
        }
        if (gpt) {
            cfg.gptoss=1;
            cfg.context=131072;
            cfg.max_reasoning_tokens=-1;
        } else if (strcmp(info.arch,"llama") || (info.tensors!=47 && info.tensors!=48)) {
            fprintf(stderr,"Unsupported GGUF for run (architecture=%s, tensors=%ld)\n",
                    info.arch,info.tensors);
            return 1;
        }
        if (strlen(path)>=sizeof(cfg.weights)) return 1;
        strcpy(cfg.weights,path);
    } else if (story_file) {
        if (inspect) return safetensors(path,NULL);
        const char *slash=strrchr(path,'/');
        int dir=slash ? slash-path+1 : 0;
        if (!run || strlen(path)>=sizeof(cfg.weights) || dir+11>sizeof(cfg.tokenizer)) return 1;
        strcpy(cfg.weights,path);
        memcpy(cfg.tokenizer,path,dir);
        strcpy(cfg.tokenizer+dir,"tok512.bin");
    }
    if (workers) cfg.workers=workers;
    if (cfg.flash) {
        if (device>=0) cfg.device=device;
        if (cfg.device==DEVICE_AUTO && !inspect) cfg.device=auto_device(0);
        if (port) cfg.port=port;
        if (context) cfg.context=context;
        if (thinking>=0) cfg.thinking=thinking;
        if (flash_budget) cfg.memory_bytes=flash_budget;
        if ((cfg.device>DEVICE_CUDA && cfg.device!=DEVICE_HIP) || adapter || vocab || draft_vocab || effort || reasoning_cap>=0 ||
            mtp>=0 || dflash>=0 || expert_mass>=0 || tensor_cores>=0) {
            fprintf(stderr,"Unsupported option for Flash profile\n");
            return 1;
        }
        if (!(path=model_path(cfg.weights,cache))) return 1;
        if (inspect) return flash_inspect(path,cfg.context);
        if (run) return flash_run(path,argv[3],limit ? limit : 64,cfg.context,cfg.thinking,
                                  cfg.memory_bytes,cfg.device,NULL,NULL,&cfg.sampling);
        return serve_flash(path,warmup>=0 ? warmup : cfg.warmup);
    }
    if (thinking>=0 || flash_budget) {
        fprintf(stderr,"Thinking and memory overrides require a Flash profile\n");
        return 1;
    }
    if (warmup<0) warmup=!run && !inspect && cfg.warmup;
    if (warmup && cfg.count) {
        fprintf(stderr,"--warmup requires a local model\n");
        return 1;
    }
    if (vocab && cfg.count && !(cfg.gptoss && run)) {
        fprintf(stderr,"--vocab requires local generation\n");
        return 1;
    }
    if (expert_mass>=0 && !cfg.snapshot) { fprintf(stderr,"Expert routing overrides require a Qwen4 profile\n"); return 1; }
    if (cfg.snapshot && !inspect) q_expert_mass=expert_mass>=0 ? expert_mass : cfg.expert_mass;
    if (q_expert_mass && !quiet)
        fprintf(stderr,"Adaptive Qwen4 routing retains at least %d%% of top-eight mass. Answers can change.\n",q_expert_mass);
    if (context && cfg.gptoss && (run || !cfg.count)) {
        if (context>131072) { fprintf(stderr,"GPT-OSS context exceeds 131072 tokens\n"); return 1; }
        cfg.context=context;
    } else if (context && !cfg.snapshot) { fprintf(stderr,"--context requires a Qwen4 profile\n"); return 1; }
    if (cfg.snapshot) q_context=context ? context : cfg.context;
    if ((effort || reasoning_cap>=0) && (!cfg.gptoss || inspect || (cfg.count && !run))) {
        fprintf(stderr,"Reasoning options require native GPT-OSS generation\n");
        return 1;
    }
    if (effort && set_gpt_effort(&cfg,effort)) {
        fprintf(stderr,"Expected --effort low, medium, high, none or off\n");
        return 1;
    }
    if (reasoning_cap>=0) cfg.max_reasoning_tokens=reasoning_cap;
    if (cfg.gptoss && cfg.max_reasoning_tokens>cfg.context) {
        fprintf(stderr,"Reasoning token limit exceeds the configured context\n");
        return 1;
    }
    if (limit>(cfg.gptoss ? cfg.context : cfg.snapshot ? q_context : 512)) {
        fprintf(stderr,"-n exceeds the configured context\n");
        return 1;
    }
    if (device>=0) cfg.device=device;
    if (adapter && (cfg.count || cfg.gptoss || cfg.snapshot ||
                    (cfg.device!=DEVICE_CPU && cfg.device!=DEVICE_CUDA && cfg.device!=DEVICE_HYBRID && cfg.device!=DEVICE_HIP))) {
        fprintf(stderr,"--adapter requires local CPU, CUDA, HIP or hybrid Stories\n");
        return 1;
    }
    if (tensor_cores>=0 && (!cfg.snapshot || inspect || (tensor_cores && cfg.device!=DEVICE_CUDA))) {
        fprintf(stderr,"Tensor Core acceleration requires Qwen4 generation with CUDA\n");
        return 1;
    }
    if (tensor_cores>=0) cfg.tensor_cores=tensor_cores;
    if (cfg.device!=DEVICE_CUDA) cfg.tensor_cores=0;
    if (device>=0 && cfg.count) {
        fprintf(stderr,"Device selection requires a local model\n");
        return 1;
    }
    if (cfg.device==DEVICE_METAL && !cfg.snapshot && !cfg.gptoss) {
        fprintf(stderr,"--metal requires a native GPT-OSS or Qwen4 profile\n");
        return 1;
    }
    if (cfg.device==DEVICE_HYBRID && (run || cfg.snapshot || cfg.workers<2)) {
        fprintf(stderr,"Hybrid mode requires a Stories server with at least two workers\n");
        return 1;
    }
    if (mtp==1 && dflash==1) {
        fprintf(stderr,"Choose either --mtp or --dflash\n");
        return 1;
    }
    if ((mtp>=0 || dflash>=0) && (!cfg.snapshot || inspect)) {
        fprintf(stderr,"Speculative decoding overrides require a Qwen4 generation profile\n");
        return 1;
    }
    int use_mtp=mtp==1 || (mtp<0 && dflash!=1 && cfg.mtp);
    int use_dflash=!use_mtp && (dflash<0 ? cfg.dflash : dflash);
    if (dflash==0 || mtp==0) q_disable_lookup();
    if (draft_vocab && (draft_vocab<4096 || !cfg.snapshot || inspect || !use_dflash)) {
        fprintf(stderr,"--draft-vocab requires DFlash2 generation and at least 4096 rows\n");
        return 1;
    }
    if (cfg.snapshot) {
        if (inspect) return inspect_qwen4(cfg.weights,cfg.draft,cfg.tokenizer,cfg.token);
        if (!quiet) fprintf(stderr,"Qwen4 context: %d tokens\n",q_context);
        if (!quiet && cfg.tensor_cores)
            fprintf(stderr,"Qwen4 Tensor Cores: BF16 mixer and DeltaNet inputs, 1760 MiB of tiles. Answers can change.\n");
        if (q_load(cfg.weights)) { fprintf(stderr,"Cannot load Qwen4 target\n"); return 1; }
    }
    if (vocab) {
        int width=cfg.snapshot ? q_vocab() : cfg.gptoss ? GPT_VOCAB : 512;
        vocab=vocab_budget(vocab,width);
        if (!vocab) {
            fprintf(stderr,"--vocab requires at least %d rows for this profile\n",width==512 ? 259 : 4096);
            return 1;
        }
        if (!quiet) fprintf(stderr,"Output vocabulary: %d/%d rows%s\n",vocab,width,
            vocab<width ? " (approximate, answers can change)" : "");
        if (cfg.snapshot) q_vocab_limit=vocab;
        else if (!cfg.gptoss) story_vocab=vocab;
    }
    if (cfg.snapshot) {
        if (use_dflash && (draft_vocab || cfg.draft_vocab)) {
            int target=q_vocab_limit ? q_vocab_limit : q_vocab();
            int rows=vocab_budget(draft_vocab ? draft_vocab : cfg.draft_vocab,q_vocab());
            q_draft_vocab_limit=rows<target ? rows : target;
            if (!quiet) fprintf(stderr,"DFlash2 vocabulary: %d rows, target: %d rows\n",
                               q_draft_vocab_limit,target);
        }
        if (qtoken_load(cfg.tokenizer,q_vocab(),q_eos())) {
            fprintf(stderr,"Cannot load Qwen4 vocabulary, merges or PCRE2 runtime\n");
            return 1;
        }
        if (cfg.device==DEVICE_CUDA) {
            cuda_set_blocking(cfg.cuda_blocking);
            int rc=cuda_staged() ? CUDA_NEEDS_STAGING : q_cuda();
            if (rc==CUDA_NEEDS_STAGING) {
                if (tensor_cores==1) {
                    fprintf(stderr,"Qwen4 Tensor Cores require coherent CUDA host memory\n");
                    return 1;
                }
                if (!quiet && cfg.tensor_cores) fprintf(stderr,"Disabling Tensor Cores for staged CUDA transfers\n");
                cfg.tensor_cores=0;
                if (q_offload(NULL,linear_open(DEVICE_CUDA,0),linear_ffn,linear_wide)) return 1;
                if (!quiet) fprintf(stderr,"Qwen4 CUDA: staged BF16 and NVFP4 projections and indexed attention on device 0\n");
            } else if (rc) return 1;
            if (cfg.tensor_cores && q_prepare_tiles()) {
                fprintf(stderr,"Cannot prepare CUDA BF16 tiles. Use --no-tensor-cores for FP32 inputs.\n");
                return 1;
            }
            q_threads(cfg.threads);
            if (!quiet && !rc) fprintf(stderr,"Qwen4 CUDA: BF16, NVFP4 and recurrent attention on device 0\n");
        } else {
            if (cfg.device==DEVICE_HIP) {
                // The native gfx1030 path needs only the HIP runtime.
                // With the plugin, also offload packed expert projections.
                HipProject (*init)(void)=cfllm_hip_init;
                Linear packed=NULL;
                if (hip_plugin_present()) {
                    void *lib=hip_library();
                    if (!lib) return 1;
                    init=dlsym(lib,"cfllm_hip_init");
                    packed=linear_open(DEVICE_HIP,1);
                    if (!packed) return 1;
                }
                HipProject grouped=init ? init() : NULL;
                if (!grouped || q_offload(grouped,packed,linear_ffn,linear_wide)) {
                    fprintf(stderr,"Cannot initialize Qwen4 HIP projections\n");
                    return 1;
                }
                if (!quiet) fprintf(stderr,"Qwen4 CPU with HIP BF16%s projections on device 0\n",packed ? " and NVFP4" : "");
            }
            if (cfg.device==DEVICE_METAL) {
                void *lib=dlopen("build/qscore.dylib",RTLD_NOW);
                if (!lib) { fprintf(stderr,"Cannot load Qwen4 Metal backend (make metal): %s\n",dlerror()); return 1; }
                const QMetal *(*init)(void)=dlsym(lib,"qscore_metal_init");
                if (!init || q_metal(init())) {
                    fprintf(stderr,"Cannot initialize Qwen4 Metal scoring\n");
                    return 1;
                }
                if (!quiet) fprintf(stderr,"Qwen4 CPU with Metal index scoring from 65536 tokens\n");
            }
            q_threads(cfg.threads);
        }
        if (use_mtp) {
            if (q_mtp_load()) {
                fprintf(stderr,"MTP requires the full Qwen4 target with one BF16 prediction layer\n");
                return 1;
            }
        } else if (use_dflash && dflash_load(cfg.draft)) {
            fprintf(stderr,"Incompatible or missing Qwen4 DFlash2 checkpoint\n");
            return 1;
        }
        if (run) return q_run(argv[3],limit ? limit : 16,&cfg.sampling);
    }
    if (cfg.gptoss) {
        if (inspect) return inspect_gptoss(cfg.weights);
        if (!cfg.count && (cfg.device==DEVICE_HIP || cfg.device==DEVICE_CUDA)) {
            if ((!run && cfg.workers!=1) || (cfg.reasoning_effort[0] &&
                strcmp(cfg.reasoning_effort,"none") && strcmp(cfg.reasoning_effort,"off")) ||
                cfg.max_reasoning_tokens>0) {
                fprintf(stderr,"GPT-OSS CUDA/HIP uses one worker and the direct final channel\n");
                return 1;
            }
            if (gpt_start(cfg.weights,cfg.device,cfg.context,vocab)) return 1;
            if (run) return gpt_run(argv[3],limit ? limit : 512,&cfg.sampling);
        } else if (run || !cfg.count) {
            if ((device>=0 && device!=DEVICE_METAL) || (!run && cfg.workers!=1)) {
                fprintf(stderr,"Native GPT-OSS requires Metal and one worker\n");
                return 1;
            }
            if (metal_open(warmup,vocab)) return 1;
            if (run) return metal_chat(-1,argv[3],limit ? limit : 512,NULL)!=0;
            if (!quiet) fprintf(stderr,"Native GPT-OSS 20B on Metal, %d tokens\n",cfg.context);
        } else if (!quiet) fprintf(stderr,"GPT-OSS reference via Ollama on port %d\n",cfg.upstream[0]);
    }
    if (inspect) return 1;
    if (port) {
        for (int i=0; i<cfg.count; i++) {
            if (cfg.upstream[i]==port) { puts("Listener would route to itself"); return 1; }
        }
        cfg.port=port;
    }
    if (!cfg.gptoss && !cfg.snapshot && !cfg.count && stories_load(cfg.weights,cfg.tokenizer)) {
        printf("Cannot load %s as FP32 stories260K. Run make fetch-stories for the sample\n",cfg.weights);
        return 1;
    }
    if (adapter && load_story_adapter(adapter)) return 1;
    int local_story=!cfg.snapshot && !cfg.gptoss && !cfg.count;
    if (local_story && cfg.device==DEVICE_HIP) {
        void *lib=hip_library();
        if (!lib) return 1;
        HipStory (*init)(void)=dlsym(lib,"cfllm_hip_stories");
        HipStory run_story=init ? init() : NULL;
        if (!run_story) { fprintf(stderr,"Cannot initialize TinyStories HIP backend\n"); return 1; }
        stories_enable_hip(run_story);
        if (!quiet) fprintf(stderr,"TinyStories FP32 on HIP device 0\n");
    }
    int story_gpu=local_story && (cfg.device==DEVICE_CUDA || cfg.device==DEVICE_HYBRID);
    if (story_gpu) {
        if (stories_enable_cuda()) return 1;
        if (!quiet) fprintf(stderr,"TinyStories FP32 on CUDA device 0 (driver JIT)%s\n",
            cfg.device==DEVICE_HYBRID ? " with CPU workers" : "");
    }
    if (run) {
        if (cfg.count) { printf("run requires a local model\n"); return 1; }
        Story *state = calloc(1,sizeof(Story));
        if (!state) return 1;
        if (story_gpu && !(state->cuda=cuda_story_open())) { free(state); return 1; }
        state->sampling=cfg.sampling;
        state->limit=limit ? limit : 64;
        double start=seconds();
        int rc=1;
        if (stories_begin(state,argv[3]) < 0) goto done;
        printf("%s",argv[3]);
        char piece[8];
        int generated=0;
        for (;;) {
            int token=stories_next(state,piece);
            if (token<0) goto done;
            if (!token) break;
            printf("%s",piece);
            generated++;
        }
        report_rate("prompt",start,generated);
        printf("\n");
        rc=0;
done:
        cuda_story_close(state->cuda);
        free(state);
        return rc;
    }
    if (cfg.snapshot && cfg.workers>1 && q_prepare_workers()) return 1;
    if (warmup) {
        double start=seconds();
        if (!quiet) fprintf(stderr,"Warming up local model...\n");
        if (warm_model(story_gpu)) {
            fprintf(stderr,"Model warmup failed\n");
            return 1;
        }
        if (!quiet) fprintf(stderr,"Model warmup completed in %.3fs\n",seconds()-start);
    }
    return start_server(story_gpu);
}
