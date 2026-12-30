#include "experts.h"
#include "capabilities.h"
// One bounded, synchronous relay per worker. No model or response buffering.
#include "config.h"
#include "cli.h"
#include "providers.h"
#include "systemone.h"
#include "pull.h"
#include "models/gguf.h"
#include "models/q4gguf.h"
#include "models/fsession.h"
#include "models/diffusion.h"
#include "models/gemma4.h"
#include "models/g4profile.h"
#include "train/tune.h"
#include "models/qwen3.h"
#include "timing.h"
#include "vocab.h"
#include "vocabulary.h"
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
static const char *worker_examples;
static int ink_context;
static Diffusion *diffusion;
static int decision_bridge;
static int (*metal_chat)(int,const char *,int,Guide *);
static int (*metal_console)(const char *,int,char **);
static int (*metal_warmup)(void);
static int (*metal_decision)(const char *,Guide *);
static int (*prepare_next)(void);
static int (*keep_warm)(int);

static int metal_open(int warmup,int rows) {
    void *lib=dlopen("build/gptoss.dylib",RTLD_NOW);
    if (!lib) { fprintf(stderr,"Cannot load GPT-OSS Metal backend (make metal): %s\n",dlerror()); return 1; }
    int (*init)(const char *,int (*)(int,const char *,int),int,int,int)=dlsym(lib,"gpt_metal_init");
    metal_chat=dlsym(lib,"gpt_metal_request");
    metal_console=dlsym(lib,"gpt_metal_console");
    metal_warmup=dlsym(lib,"gpt_metal_warmup");
    metal_decision=dlsym(lib,"gpt_metal_decision");
    if (warmup) {
        prepare_next=dlsym(lib,"gpt_metal_prepare");
        keep_warm=dlsym(lib,"gpt_metal_keep_warm");
    }
    if (!init || !metal_chat) {
        fprintf(stderr,"Rebuild the GPT-OSS backend with make metal\n");
        return 1;
    }
    if (init(cfg.weights,send_all,quiet,cfg.context,rows)) {
        fprintf(stderr,"Cannot initialize GPT-OSS Metal for %s\n",cfg.weights);
        return 1;
    }
    if (output_allowed) {
        void (*filter)(const unsigned char *)=dlsym(lib,"gpt_metal_filter");
        if (!filter) { fprintf(stderr,"Rebuild the Metal backend with make metal\n"); return 1; }
        filter(output_allowed);
    }
    if (bench_stats) {
        void (*collect)(BenchStats *)=dlsym(lib,"gpt_metal_benchmark");
        if (!collect) { fprintf(stderr,"Rebuild the Metal backend with make metal\n"); return 1; }
        collect(bench_stats);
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

// Warm shared weights and kernels before accepting requests.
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
        if (q_has_tiles() && dflash_enabled() && q_context>=64 && q_can_speculate(&greedy,Q_TILE+1,Q_TILE))
            return q_warm_header();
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
    if (fd<0) { fprintf(stderr,"%s\n",message); return; }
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
    if (diffusion && (tags || decision || show)) { fail(client,404,"Unsupported diffusion route"); return; }
    if (diffusion && get) {
        char models[384];
        int n=snprintf(models,sizeof(models),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
            "{\"object\":\"list\",\"data\":[{\"id\":\"diffusion\",\"object\":\"model\","
            "\"owned_by\":\"cfllm\",\"max_model_len\":%d}]}\n",diffusion->context);
        send_all(client,models,n);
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
            "\"capabilities\":[\"completion\",%s\"decision\"],\"max_model_len\":%d}]}\n",backend.name,
            cfg.drop_caps & (1<<CAP_TOOLS) ? "" : "\"tools\",",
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
        if (diffusion) {
            if (memchr(chat,0,length)) fail(client,400,"Invalid JSON body");
            else if (!is_chat && strcmp(buf,"POST /v1/completions HTTP/1.1")) fail(client,404,"Unsupported diffusion route");
            else diff_reply(client,diffusion,chat,is_chat,NULL);
            free(chat);
            return;
        }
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
            if (cfg.drop_caps & (1<<CAP_TOOLS)) dialect=GUIDE_QWEN4_NO_TOOLS;
            if (!error && is_chat && !gemma) error=guide_prepare(&sampling.guide,&chat,state!=NULL,dialect);
            // Consume the bounded POST body before closing so a late body packet
            // cannot reset the connection while the client reads the 404.
            if (!is_chat && (cfg.gptoss || gemma || qwen3))
                fail(client,404,qwen3 ? "Qwen3 supports chat completions" :
                     gemma ? "Gemma 4 supports chat completions" : "GPT-OSS supports chat completions");
            else if (!strcmp(buf,"POST /v1/responses HTTP/1.1"))
                fail(client,404,"Local model supports completions and chat completions");
            else if (error) fail(client,400,error);
            else if (ink_context) ink_reply(client,chat,is_chat,ink_context,&sampling,NULL);
            else if (cfg.flash) flash_reply(client,flash_session,chat,is_chat,cfg.thinking,&sampling,NULL);
            else if (metal_chat) {
                int rc=metal_chat(client,chat,0,sampling.guide);
                if (rc==404) fail(client,404,"Model not available. This server provides gpt-oss:20b. Check the chat and tool agent models.");
                else if (rc) fail(client,rc,rc==400 ? "Invalid GPT-OSS messages, sampling options or context length" : "Metal decode failed");
            }
            else local_reply(client,state,chat,is_chat,&sampling,model,NULL);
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

// A sequential client normally wants the decoder that just finished.
// Keep one idle worker in accept and hand sockets to the most recently
// available peer. When all peers are busy the acceptor serves directly.
// No scheduling lock is held during accept, socket I/O or inference.
typedef struct IdleWorker {
    struct IdleWorker *next;
    pthread_cond_t ready;
    int client;
} IdleWorker;

static int accept_local(IdleWorker *self,int previous) {
    static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
    static IdleWorker *idle;
    static int accepting;
    pthread_mutex_lock(&lock);
    if (accepting) {
        self->client=-1;
        self->next=idle;
        idle=self;
        // A client reading until EOF can immediately connect again.
        // Publish this worker before close, with no socket I/O under lock.
        if (previous>=0) {
            pthread_mutex_unlock(&lock);
            close(previous);
            pthread_mutex_lock(&lock);
        }
        while (self->client<0) pthread_cond_wait(&self->ready,&lock);
        pthread_mutex_unlock(&lock);
        return self->client;
    }
    accepting=1;
    pthread_mutex_unlock(&lock);
    if (previous>=0) close(previous);
    for (;;) {
        int client=accept(listener,NULL,NULL);
        pthread_mutex_lock(&lock);
        if (!idle || client<0) {
            accepting=0;
            pthread_mutex_unlock(&lock);
            return client;
        }
        IdleWorker *peer=idle;
        idle=peer->next;
        peer->client=client;
        pthread_cond_signal(&peer->ready);
        pthread_mutex_unlock(&lock);
    }
}

static void *worker(void *gpu) {
    if (cfg.snapshot) {
        if (q_worker_start(gpu)) exit(1);
        q_threads(cfg.threads);
    }
    if (cfg.flash) {
        flash_session=gpu;
        if (fs_bind(flash_session)) exit(1);
    }
    if ((cfg.gptoss || cfg.snapshot || cfg.flash) && (cfg.learn[0] || worker_examples)) {
        int model=cfg.gptoss ? LOCAL_GPT : cfg.flash ? LOCAL_FLASH : LOCAL_QWEN;
        if (local_learn(model,flash_session,cfg.learn[0]!=0,worker_examples)) exit(1);
    }
    int story=!diffusion && !ink_context && !cfg.flash && !cfg.count && !cfg.snapshot && !cfg.gptoss && !cfg.profile;
    Story *state = story ? calloc(1,sizeof(Story)) : NULL;
    if (story && !state) exit(1);
    if (state && gpu) {
        state->cuda=cuda_story_open();
        if (!state->cuda) exit(1);
    }
    IdleWorker self={NULL,PTHREAD_COND_INITIALIZER,-1};
    int affinity=cfg.workers>1 && (cfg.snapshot || cfg.flash ||
                                  (story && cfg.device!=DEVICE_HYBRID));
    worker_ready();
    int previous=-1;
    for (;;) {
        // A residency request expires quickly on an idle Metal queue.
        // Sleep on the listener and stop refreshing after the idle timeout.
        if (keep_warm) {
            struct pollfd ready={listener,POLLIN,0};
            while (poll(&ready,1,500)==0 && keep_warm(cfg.idle)) {}
        }
        int client=affinity ? accept_local(&self,previous) : accept(listener,NULL,NULL);
        previous=-1;
        if (client < 0) { sleep(1); continue; }
        serve(client,state);
        if (affinity) { previous=client; continue; }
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

int diff_listen(Diffusion *d,int port) {
    diffusion=d;
    cfg.port=port;
    cfg.workers=1;
    cfg.idle=60;
    cfg.max_body=1048576;
    listener=local_socket(port,1);
    if (listener<0) { perror("bind"); return 1; }
    worker(NULL);
    return 0;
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
    // On Thor the startup thread decodes more slowly, even on the same
    // CPU as a serving thread. Hand off its drained CUDA workspace once.
    QWorker *warm=cfg.snapshot ? q_worker_detach() : NULL;
    if (warm) {
        pthread_t id;
        int rc=pthread_create(&id,&attr,worker,warm);
        pthread_attr_destroy(&attr);
        return rc || pthread_join(id,NULL);
    }
    pthread_attr_destroy(&attr);
    worker(gpu);
    return 0;
}

// A driver library alone does not imply a usable GPU. The embedded PTX
// starts at SM 70. Packed BF16 projections additionally need SM 80.
int cli_cuda_major(void) {
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    if (!lib) return 0;
    int (*init)(unsigned)=dlsym(lib,"cuInit");
    int (*devices)(int *)=dlsym(lib,"cuDeviceGetCount");
    int (*get)(int *,int)=dlsym(lib,"cuDeviceGet");
    int (*attribute)(int *,int,int)=dlsym(lib,"cuDeviceGetAttribute");
    int count=0,device,major=0;
    int ok=init && devices && get && attribute && !init(0) && !devices(&count) &&
           count>0 && !get(&device,0) && !attribute(&major,75,device);
    dlclose(lib);
    return ok ? major : 0;
}

static int hip_available(int model) {
    if (model==LOCAL_STRATA) return hip_runtime_available();
    if (model==LOCAL_INK || (model==LOCAL_QWEN && !hip_plugin_present()))
        return hip_native_available();
    void *lib=hip_plugin_present() ? hip_library(0) : NULL;
    if (!lib) return 0;
    int count=0;
    int (*devices)(int *)=dlsym(lib,"hipGetDeviceCount");
    return devices && !devices(&count) && count>0 &&
           dlsym(lib,model==LOCAL_STORY ? "cfllm_hip_stories" : "cfllm_hip_linear_v4") &&
           (model!=LOCAL_QWEN || dlsym(lib,"cfllm_hip_init"));
}

int cli_auto_device(int model,int automatic) {
    int major=cli_cuda_major();
    int device=model==LOCAL_GPT || model==LOCAL_STRATA ? DEVICE_AUTO : DEVICE_CPU;
    if (major>=7) device=DEVICE_CUDA;
    else if (hip_available(model)) device=DEVICE_HIP;
#if defined(__APPLE__) || defined(__CF_TARGET_DARWIN__)
    else if (model==LOCAL_GPT || (model==LOCAL_QWEN &&
             !access("build/qscore.dylib",R_OK) && !access("build/qscore.metal",R_OK))) device=DEVICE_METAL;
#endif
    // An explicit --tensor-cores still goes through normal validation.
    if (automatic && major<8 && (model==LOCAL_QWEN || model==LOCAL_QWEN3)) cfg.tensor_cores=0;
    if (automatic && !quiet && device>=0)
        fprintf(stderr,"Auto device: %s\n",device==DEVICE_CUDA ? "CUDA" :
                device==DEVICE_HIP ? "HIP" : device==DEVICE_METAL ? "Metal" : "CPU");
    return device;
}

// Flash needs the validated GGUF tensor types before choosing Metal.
static int flash_device(int automatic) {
#if defined(__APPLE__) || defined(__CF_TARGET_DARWIN__)
    return DEVICE_AUTO;
#else
    return cli_auto_device(LOCAL_FLASH,automatic);
#endif
}

// Each CPU decoder has its own pool, including the calling thread.
int cli_auto_threads(int threads,int workers) {
    long cpus=sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus<=0) return threads;
    long available=cpus/(workers>0 ? workers : 1);
    return available<1 ? 1 : available<threads ? (int)available : threads;
}

// A server can receive greedy requests even if the default is sampling.
// In a CLI process the sampling settings and output bound are already fixed.
static int auto_dflash(int run,int limit) {
    if (!q_on_cuda() || cfg.learn[0] || worker_examples || !cf_draft_enabled()) return 0;
    if (run && !q_can_speculate(&cfg.sampling,limit,q_context-1)) return 0;
    char path[1100];
    snprintf(path,sizeof(path),"%s/model.safetensors",cfg.draft);
    if (access(path,R_OK)) return 0;
    // Use the shipped full and compact proposal budgets. The target still
    // scores its entire selected vocabulary.
    if (!cfg.draft_vocab) cfg.draft_vocab=q_vocab()==248320 ? 65536 : 32768;
    return 1;
}

static int memory_override(const char *learn) {
    if (*learn && strcmp(learn,":memory:")) {
        fprintf(stderr,"File replay requires Gemma 4. Use --learn for in-memory drafts.\n");
        return 1;
    }
    strcpy(cfg.learn,learn);
    return 0;
}

static int converse(Console *c,int model,int default_limit) {
    c->model=model;
    c->sampling=cfg.sampling;
    c->thinking=cfg.thinking;
    if (!c->limit) {
        if (c->interactive && model!=LOCAL_STORY)
            default_limit=cfg.context>1 && cfg.context<1024 ? cfg.context/2 : 512;
        c->limit=default_limit;
    }
    if ((model==LOCAL_QWEN || model==LOCAL_GPT || model==LOCAL_FLASH) &&
        (cfg.learn[0] || worker_examples) &&
        local_learn(model,c->flash,cfg.learn[0]!=0,worker_examples)) return 1;
    return console_chat(c);
}

static int start_flash(const char *path,int warmup,Console *console,const char *adapter) {
    if (console) cfg.workers=1;
    if (fs_load(&flash_engine,path,cfg.context,cfg.device,cfg.memory_bytes,cfg.workers)) return 1;
    cfg.context=flash_engine.cap;
    int n=0,rc=1;
    if (fs_adapter(&flash_engine,adapter)) goto done;
    if (console && console->limit>=cfg.context) {
        fprintf(stderr,"Flash output limit must be smaller than the context\n");
        goto done;
    }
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
    if (console) {
        console->flash=flash_workers;
        if (fs_bind(console->flash)) goto done;
        rc=converse(console,LOCAL_FLASH,64);
    } else {
        if (!quiet) fprintf(stderr,"%s Flash server on %s, estimated %ld bytes for %d worker(s)\n",
            flash_engine.model.shape->name,flash_engine.backend,flash_engine.estimate,n);
        rc=start_server(0);
    }
done:
    while (n>0) fs_free(flash_workers+--n);
    fs_unload(&flash_engine);
    return rc;
}

int inference(int argc,char **argv) {
    int original_argc=argc;
    // Qwen3 has its own adapter and chat parser. Move options before
    // the command or model behind the directory, preserving the prompt.
    int first=1,command=0;
    while (first<argc) {
        if (!command && (!strcmp(argv[first],"run") || !strcmp(argv[first],"chat")))
            command=first++;
        else if (!strcmp(argv[first],"--auto") || !strcmp(argv[first],"--cpu") || !strcmp(argv[first],"--cuda") ||
            !strcmp(argv[first],"--hip") || !strcmp(argv[first],"-q") ||
            !strcmp(argv[first],"--tensor-cores") || !strcmp(argv[first],"--no-tensor-cores") ||
            !strcmp(argv[first],"--learn") || !strcmp(argv[first],"--no-learn") ||
            !strncmp(argv[first],"--learn=",8)) first++;
        else if (!strcmp(argv[first],"-n") || !strcmp(argv[first],"--adapter") ||
                 !strcmp(argv[first],"--vocab") || !strcmp(argv[first],"--threads") || !strcmp(argv[first],"--system") ||
                 !strcmp(argv[first],"--learn-from")) first+=2;
        else break;
    }
    if (command && first+1<argc && !strcmp(argv[first],"qwen3")) {
        char *name=argv[command], *model=argv[first], *dir=argv[first+1];
        memmove(argv+command+3,argv+command+1,(first-command-1)*sizeof(*argv));
        memmove(argv+4,argv+1,(command-1)*sizeof(*argv));
        argv[1]=name; argv[2]=model; argv[3]=dir;
        return q3_run(argc,argv);
    }
    const char *adapter=NULL,*learn=NULL,*examples=NULL,*system=NULL;
    const char *drop=NULL,*top=NULL,*selection=NULL;
    const char *caps=NULL;
    cfg.sampling.top_p=1;
    cfg.sampling.seed=-1;
    int mlx=0;
    int port=0, workers=0, limit=0, device=-1, context=0, vocab=0, draft_vocab=0;
    const char *effort=NULL;
    int reasoning_cap=-1;
    long flash_budget=0;
    const char *image=NULL,*projector=NULL;
    int thinking=-1;
    const char *overtone_dir=NULL;
    int bd_width=0;
    int args=1, automatic=0, dflash=-1, mtp=-1, expert_mass=-1, tensor_cores=-1, warmup=-1;
    for (int i=1; i<argc; i++) {
        if (!strcmp(argv[i],"-h") || !strcmp(argv[i],"--help")) {
            return cli_help(NULL);
        }
        if (!strcmp(argv[i],"-q")) quiet=1;
        else if (!strcmp(argv[i],"--auto")) {
            if (automatic) { fprintf(stderr,"Specify --auto once\n"); return 1; }
            automatic=1;
        }
        else if (!strcmp(argv[i],"--system")) {
            if (system || !argv[++i]) { fprintf(stderr,"Specify --system once with text\n"); return 1; }
            system=argv[i];
        } else if (!strcmp(argv[i],"--think") || !strcmp(argv[i],"--no-think")) {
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
        else if (!strcmp(argv[i],"--drop-caps")) {
            if (caps || !(caps=argv[++i])) {
                fprintf(stderr,"Use --drop-caps once with tools,image,video,vision,audio,voice,mtp\n");
                return 1;
            }
        }
        else if (!strcmp(argv[i],"--drop-experts") || !strcmp(argv[i],"--expert-top")) {
            const char **dest=!strcmp(argv[i],"--expert-top") ? &top : &drop;
            if (*dest || !argv[++i] || !*argv[i]) { fprintf(stderr,"Specify one expert selection per option\n"); return 1; }
            *dest=argv[i];
        }
        else if (!strcmp(argv[i],"--vocab") || !strcmp(argv[i],"--draft-vocab")) {
            const char *option=argv[i];
            int *budget=!strcmp(option,"--vocab") ? &vocab : &draft_vocab;
            const char *s=argv[++i];
            if (budget==&vocab && selection) { fprintf(stderr,"Specify --vocab once\n"); return 1; }
            if (budget==&vocab && !vocab && s && *s && strspn(s,"0123456789")!=strlen(s)) {
                selection=s;
                continue;
            }
            long n=s ? strtol(s,NULL,10) : 0;
            if (*budget || n<=0 || strspn(s,"0123456789")!=strlen(s)) {
                fprintf(stderr,"Specify %s once with a positive row limit\n",option);
                return 1;
            }
            *budget=n>2147483647 ? 2147483647 : (int)n;
        }
        else if (!strcmp(argv[i],"--diffusion")) {
            if (overtone_dir || !argv[++i] || !*argv[i]) return 1;
            overtone_dir=!strcmp(argv[i],"overtone") ? "build/models/overtone" : argv[i];
        }
        else if (!strcmp(argv[i],"--block-size")) {
            if (bd_width || !argv[++i] || (strcmp(argv[i],"4") && strcmp(argv[i],"8"))) {
                fprintf(stderr,"Use --block-size 4 or 8 with --diffusion overtone\n");
                return 1;
            }
            bd_width=atoi(argv[i]);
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
        } else if (!strcmp(argv[i],"--mlx")) {
            if (device>=0) { fprintf(stderr,"Specify one device option\n"); return 1; }
            device=DEVICE_METAL;
            mlx=1;
        } else if (!strcmp(argv[i],"--cpu") || !strcmp(argv[i],"--cuda") || !strcmp(argv[i],"--hip") || !strcmp(argv[i],"--metal") || !strcmp(argv[i],"--hybrid")) {
            if (device>=0) { fprintf(stderr,"Specify one device option\n"); return 1; }
            device=!strcmp(argv[i],"--cpu") ? DEVICE_CPU :
                   !strcmp(argv[i],"--hip") ? DEVICE_HIP :
                   !strcmp(argv[i],"--metal") ? DEVICE_METAL :
                   !strcmp(argv[i],"--cuda") ? DEVICE_CUDA : DEVICE_HYBRID;
        } else if (!strcmp(argv[i],"-c") || !strcmp(argv[i],"--context")) {
            if (context || !(context=cli_context(argv[++i]))) {
                fprintf(stderr,"Specify -c or --context once with 1 to %d tokens (k/K = 1024 tokens)\n",Q_MAX_CONTEXT);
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
    int chat = argc>1 && !strcmp(argv[1],"chat");
    if (chat && (argc<3 || argc>4 || argv[2][0]=='-' || (argc==4 && argv[3][0]=='-')))
        return cli_usage("chat");
    int run = chat || (argc == 4 && !strcmp(argv[1],"run"));
    int inspect = argc == 3 && !strcmp(argv[1],"inspect");
    if (argc>1 && !run && !strcmp(argv[1],"run")) return cli_usage("run");
    if (argc>1 && !inspect && !strcmp(argv[1],"inspect")) return cli_usage("inspect");
    if (system && (!run || chat_mode)) {
        fprintf(stderr,"--system requires chat or a plain run prompt\n");
        return 1;
    }
    if (adapter && inspect) { fprintf(stderr,"--adapter requires generation\n"); return 1; }
    if ((limit && !run) || ((port || workers) && (run || inspect)) || (!run && !inspect && argc > 2)) {
        cli_help(NULL);
        return 1;
    }
    if (warmup>=0 && (inspect || run)) { fprintf(stderr,"Warmup options require a server\n"); return 1; }
    if (inspect && learn) { fprintf(stderr,"--learn requires Gemma 4, Qwen3 NVFP4, Qwen4, Flash or local GPT-OSS generation\n"); return 1; }
    if (inspect && vocab) { fprintf(stderr,"--vocab requires local generation\n"); return 1; }
    if (inspect && expert_mass>=0) { fprintf(stderr,"Expert routing overrides require generation\n"); return 1; }
    if (inspect && (device>=0 || automatic)) { fprintf(stderr,"Device selection requires generation\n"); return 1; }
    const char *path = run || inspect ? argv[2] : argc == 2 ? argv[1] : "etc/cfllm.toml";
    if (!strcmp(path,"qwen4")) path="etc/qwen4.toml";
    char cache[1024];
    if ((run || inspect) && !(path=model_path(path,cache))) return 1;
    char projector_path[1024];
    if (image || projector) {
        GgufInfo probe;
        if (automatic && device<0) device=cli_auto_device(LOCAL_FLASH,1);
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
    int q4gguf=0;
    int gguf=(ext && !strcmp(ext,".gguf")) || gguf_magic(path);
    if (mlx) {
        GgufInfo probe;
        if (!gguf || gguf_probe(path,&probe,0) || strcmp(probe.arch,"qwen4exp")) {
            fprintf(stderr,"--mlx requires a Qwen4 GGUF checkpoint\n");
            return 1;
        }
    }
    int story_file=ext && (!strcmp(ext,".safetensors") || (run && !strcmp(ext,".bin")));
    int profile=!inkling && !gguf && !story_file;
    if (profile && read_config(path,&cfg)) return 1;
    if (cfg.profile==PROFILE_CATALOG) {
        if (run || original_argc!=argc+(port ? 2 : 0)) return cli_usage("router");
        return cli_catalog(argv[0],path,port,inspect);
    }
    if (inspect && profile && !cfg.count && !cfg.snapshot && !cfg.flash && !cfg.gptoss &&
        !cfg.profile && gguf_magic(cfg.weights)) {
        gguf=1;
        path=cfg.weights;
    }
    double setup_start=cfg.snapshot ? seconds() : 0;
    if (automatic && cfg.count) {
        fprintf(stderr,"--auto requires a local model\n");
        return 1;
    }
    if (caps && (!cfg.snapshot || inspect)) {
        fprintf(stderr,"--drop-caps requires a Qwen4 snapshot for local generation\n");
        return 1;
    }
    if (caps && !(cfg.drop_caps=capability_drops(caps,cfg.drop_caps))) {
        fprintf(stderr,"Use --drop-caps with tools,image,video,vision,audio,voice,mtp\n");
        return 1;
    }
    int controls=cfg.drop_caps & ~(1<<CAP_MTP);
    if (!inspect && (cfg.drop_caps & (1<<CAP_MTP))) {
        if (mtp==1) { fprintf(stderr,"MTP is disabled for this profile\n"); return 1; }
        mtp=0;
    }
    if (!inspect && controls && vocab) {
        fprintf(stderr,"Use an ID or group selection instead of a numeric row budget with --drop-caps\n");
        return 1;
    }
    if (overtone_dir || bd_width) {
        if (!overtone_dir || !cfg.snapshot || inspect || dflash>=0 || mtp>=0 || vocab ||
            selection || controls || examples || learn || cfg.learn[0]) {
            fprintf(stderr,"Use --diffusion overtone with a full CUDA Qwen4 profile and no other draft or vocabulary limits\n");
            return 1;
        }
        dflash=mtp=0;
    }
    if (selection || (!inspect && controls)) {
        if (inspect || cfg.count || (cfg.profile==PROFILE_INKLING && !cfg.native_ink) ||
            (inkling && dflash>0)) {
            fprintf(stderr,"Vocabulary selection requires native generation\n");
            return 1;
        }
        if (vocabulary_filter_caps(path,selection,cfg.snapshot,controls)) return 1;
    }
    if (drop || top) {
        if (inspect || cfg.count || (cfg.profile==PROFILE_INKLING && !cfg.native_ink) ||
            (inkling && dflash>0)) {
            fprintf(stderr,"Expert selection requires native generation or inspect --experts\n");
            return 1;
        }
        if (expert_configure(path,drop,top)) return 1;
    }
    if (!system) system=cfg.system;
    Console session={.interactive=chat,.initial=argc==4 ? argv[3] : NULL,.system=system,.limit=limit};
    Console *console=run && !chat_mode && (chat || *system) ? &session : NULL;
    if (console && (cfg.count || image)) {
        fprintf(stderr,"Chat and system prompts require a local text model\n");
        return 1;
    }
    if (examples && (inspect || (learn && !*learn) || !*examples || !strcmp(examples,"-") ||
        (!gguf && !cfg.gptoss && !cfg.snapshot && !cfg.flash &&
         cfg.profile!=PROFILE_QWEN3 && cfg.profile!=PROFILE_GEMMA4))) {
        fprintf(stderr,"--learn-from requires Qwen3 NVFP4, Gemma 4 or a local Qwen4, GPT-OSS or Flash server and a JSONL file without --no-learn\n");
        return 1;
    }
    if (!inspect && !examples && cfg.learn_from[0] && (!learn || *learn)) examples=cfg.learn_from;
    if (examples && run && !console && (cfg.gptoss || cfg.snapshot || cfg.flash)) {
        fprintf(stderr,"Qwen4, GPT-OSS and Flash draft imports require a local server\n");
        return 1;
    }
    if (!run || console) worker_examples=examples;
    if (learn && !gguf && !cfg.gptoss && !cfg.snapshot && !cfg.flash &&
        cfg.profile!=PROFILE_GEMMA4 && cfg.profile!=PROFILE_QWEN3) {
        fprintf(stderr,"--learn requires Gemma 4, Qwen3 NVFP4, Qwen4, Flash or local GPT-OSS generation\n");
        return 1;
    }
    if (profile) {
        if (chat_mode && cfg.profile!=PROFILE_GEMMA4 && cfg.profile!=PROFILE_QWEN3) {
            fprintf(stderr,"Use a Qwen3 or Gemma 4 profile with --chat or --chat-stream\n");
            return 1;
        }
        if (cfg.profile && device<0 && !automatic) device=cfg.device;
        if (cfg.profile==PROFILE_QWEN3) {
            if (automatic && device<0) device=cli_auto_device(LOCAL_QWEN3,1);
            if (automatic) cfg.threads=cli_auto_threads(cfg.threads,1);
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
            if (q3_learn(learn ? learn : cfg.learn,examples)) return 1;
            if (console) {
                if (q3_start(cfg.weights,device,cfg.threads,adapter,tiles)) return 1;
                return converse(console,LOCAL_QWEN3,128);
            }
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
            fprintf(stderr,"Use -c, -n, -p and a supported device for Inkling\n");
            return 1;
        }
        int native=cfg.native_ink || (!profile && dflash<=0);
        if (automatic && device<0) device=cli_auto_device(native ? LOCAL_INK : LOCAL_STRATA,1);
        if (native) {
            if (!profile) {
                if (device<0) device=DEVICE_CPU;
                if (!context) context=8192;
                if (!run && !inspect && !port) port=8181;
                cfg.threads=8;
            }
            if (dflash>0 || thinking>=0 || flash_budget) {
                fprintf(stderr,"Native Inkling does not use a draft model or Flash options\n");
                return 1;
            }
            if (automatic) cfg.threads=cli_auto_threads(cfg.threads,1);
            InkOptions opts={.device=device,.port=port,.context=context,.limit=limit ? limit : 32,.console=console,
                             .threads=cfg.threads,.inspect=inspect};
            return ink_run(path,run ? session.initial : NULL,&opts);
        }
        if (console) {
            fprintf(stderr,"Use the native Inkling profile for chat or system prompts\n");
            return 1;
        }
        if (bench_stats) {
            fprintf(stderr,"Use cfllm bench -p PORT for an external Strata server\n");
            return 1;
        }
        return inkling_launch(packaged ? NULL : path,device,run ? argv[3] : NULL,limit,context,port,dflash,inspect);
    }
    if (gguf) {
        GgufInfo info;
        if (gguf_probe(path,&info,0)) return 1;
        q4gguf=!strcmp(info.arch,"qwen4exp");
        int gpt=!strcmp(info.arch,"gptoss") || !strcmp(info.arch,"gpt-oss");
        if ((chat_mode || (examples && run && !console) || ((learn || examples) && !gpt && !flash_candidate(&info)) ||
             cfg.profile==PROFILE_GEMMA4) && strcmp(info.arch,"gemma4")) {
            fprintf(stderr,"Expected a Gemma 4 GGUF in %s\n",path);
            return 1;
        }
        if (inspect) {
            printf("architecture=%s GGUF v%u tensors=%ld metadata=%ld\n",
                   info.arch,info.version,info.tensors,info.keys);
            if (q4gguf) return q4_gguf(path,1);
            if (gpt) return inspect_gptoss(path);
            if (flash_candidate(&info)) return flash_inspect(path,context);
            return 0;
        }
        if (device<0 && !gpt) {
            if (flash_candidate(&info)) device=flash_device(automatic);
            else if (!strcmp(info.arch,"gemma4")) device=cli_auto_device(LOCAL_GEMMA4,automatic);
        }
        if (!run && !cfg.profile) {
            cfg.port=port ? port : 8187;
            cfg.workers=workers ? workers : 1;
            cfg.max_body=8388608;
            cfg.idle=120;
            if (device>=0) cfg.device=device;
        }
        if (flash_candidate(&info)) {
            if (learn && memory_override(learn)) return 1;
            if ((device>DEVICE_CUDA && device!=DEVICE_HIP && device!=DEVICE_METAL) || vocab || draft_vocab || effort || reasoning_cap>=0 ||
                mtp>=0 || dflash>=0 || expert_mass>=0 || tensor_cores>=0) {
                fprintf(stderr,"Unsupported option for Flash text generation\n");
                return 1;
            }
            if (!run || console) {
                cfg.flash=1;
                cfg.device=device;
                cfg.context=context;
                cfg.memory_bytes=flash_budget;
                cfg.thinking=thinking>0;
                return start_flash(path,warmup>0,console,adapter);
            }
            return flash_run(path,argv[3],limit ? limit : 64,context,thinking>0,flash_budget,device,image,projector,NULL,adapter);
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
            g4_set_learn(learn ? learn : cfg.learn_set ? cfg.learn : NULL,examples);
            g4_set_tensor_cores(tensor_cores);
            int cached=cfg.mtp && device==DEVICE_CUDA && tensor_cores!=0 &&
                       !access(GEMMA_ASSISTANT_PATH,F_OK);
            if (mtp==1 || (mtp<0 && (cfg.draft[0] || cached))) {
                if (device!=DEVICE_METAL && (device!=DEVICE_CUDA || tensor_cores==0)) {
                    fprintf(stderr,"Gemma MTP requires Metal or CUDA Tensor Cores\n");
                    return 1;
                }
                if (!cfg.draft[0] && !cached && access(GEMMA_ASSISTANT_PATH,F_OK)) {
                    fprintf(stderr,"Run ./cfllm pull gemma4:31b-assistant before using --mtp\n");
                    return 1;
                }
                g4_set_assistant(cfg.draft[0] ? cfg.draft : GEMMA_ASSISTANT_PATH,
                                 mtp==1 || cfg.draft[0]);
            }
            if ((device>DEVICE_CUDA && device!=DEVICE_HIP && device!=DEVICE_METAL) || adapter || vocab || draft_vocab || effort ||
                reasoning_cap>=0 || dflash>=0 || expert_mass>=0 ||
                thinking>=0 || flash_budget) {
                fprintf(stderr,"Gemma 4 31B supports --cpu, --cuda, --hip, --metal, -q, -c and -n for text generation\n");
                return 1;
            }
            if (chat_mode) return g4_chat_cli(path,argv[3],limit ? limit : 128,
                                            device<0 ? DEVICE_CPU : device,chat_mode==2,cfg.context);
            if (console) {
                if (g4_start(path,device,cfg.context)) return 1;
                return converse(console,LOCAL_GEMMA4,64);
            }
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
        if (q4gguf) {
            if ((device>=0 && device!=DEVICE_CPU && device!=DEVICE_METAL && device!=DEVICE_HIP) || mtp==1 || dflash==1) {
                fprintf(stderr,"Qwen4 GGUF supports --cpu, --hip, --metal or --mlx without MTP or DFlash2\n");
                return 1;
            }
            if (device<0) {
                void *lib=automatic && hip_plugin_present() ? hip_library(0) : NULL;
                device=lib && dlsym(lib,"cfllm_q4_hip_v1") && hip_available(LOCAL_QWEN)
                    ? DEVICE_HIP : DEVICE_CPU;
            }
            cfg.snapshot=1;
            cfg.context=Q_CONTEXT;
            cfg.threads=8;
            cfg.workers=workers ? workers : 1;
            setup_start=seconds();
        } else if (gpt) {
            cfg.gptoss=1;
            cfg.device=DEVICE_AUTO;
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
    if ((cfg.gptoss || cfg.snapshot || cfg.flash) && learn && memory_override(learn)) return 1;
    if (cfg.flash) {
        if (device>=0) cfg.device=device;
        else if (!inspect && (automatic || cfg.device==DEVICE_AUTO))
            cfg.device=flash_device(automatic);
        if (port) cfg.port=port;
        if (context) cfg.context=context;
        if (thinking>=0) cfg.thinking=thinking;
        if (flash_budget) cfg.memory_bytes=flash_budget;
        if ((cfg.device>DEVICE_CUDA && cfg.device!=DEVICE_HIP && cfg.device!=DEVICE_METAL) || vocab || draft_vocab || effort || reasoning_cap>=0 ||
            mtp>=0 || dflash>=0 || expert_mass>=0 || tensor_cores>=0) {
            fprintf(stderr,"Unsupported option for Flash profile\n");
            return 1;
        }
        if (!(path=model_path(cfg.weights,cache))) return 1;
        if (inspect) return flash_inspect(path,cfg.context);
        if (run && !console) return flash_run(path,argv[3],limit ? limit : 64,cfg.context,cfg.thinking,
                                  cfg.memory_bytes,cfg.device,NULL,NULL,&cfg.sampling,adapter);
        return start_flash(path,!console && (warmup>=0 ? warmup : cfg.warmup),console,adapter);
    }
    if (thinking>=0 || flash_budget) {
        fprintf(stderr,"Thinking and memory overrides require a Flash profile\n");
        return 1;
    }
    if (automatic && device<0 && !cfg.gptoss)
        device=cli_auto_device(cfg.snapshot ? LOCAL_QWEN : LOCAL_STORY,1);
    if (warmup<0 && !cfg.snapshot) warmup=!run && !inspect && cfg.warmup;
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
    if (cfg.gptoss && !inspect && (run || !cfg.count)) {
        if (automatic && device<0) cfg.device=DEVICE_AUTO;
        if (cfg.device==DEVICE_AUTO) cfg.device=cli_auto_device(LOCAL_GPT,automatic);
#if !defined(__APPLE__) && !defined(__CF_TARGET_DARWIN__)
        if (cfg.device==DEVICE_METAL) {
            fprintf(stderr,"GPT-OSS Metal requires macOS. Use --cuda or --hip on this platform.\n");
            return 1;
        }
        if (cfg.device==DEVICE_AUTO) {
            fprintf(stderr,"No CUDA or HIP GPU detected for GPT-OSS. Check GPU access and run make hip for Radeon.\n");
            return 1;
        }
#endif
    }
    if (cfg.gptoss && (cfg.learn[0] || worker_examples) && !inspect &&
        (cfg.count || (cfg.device!=DEVICE_CUDA && cfg.device!=DEVICE_HIP))) {
        fprintf(stderr,"GPT-OSS learning requires local CUDA or HIP generation\n");
        return 1;
    }
    if (adapter && !overtone_dir && (cfg.count || cfg.gptoss || cfg.snapshot ||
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
    // Resolve the optional draft after CUDA selects native or staged
    // execution. An explicit draft or row budget requires a valid checkpoint.
    if (automatic && draft_vocab && dflash<0) dflash=1;
    int auto_draft=!q4gguf && automatic && !use_mtp && dflash<0;
    int use_dflash=!use_mtp && !auto_draft && (dflash<0 ? cfg.dflash : dflash);
    if (cfg.snapshot && (cfg.learn[0] || worker_examples) && !inspect &&
        (cfg.device!=DEVICE_CUDA || use_mtp || use_dflash)) {
        fprintf(stderr,"Qwen4 learning requires CUDA without MTP or DFlash2\n");
        return 1;
    }
    if (!cfg.learn[0] && !worker_examples && (dflash==0 || mtp==0)) q_disable_lookup();
    if (draft_vocab && (draft_vocab<4096 || !cfg.snapshot || inspect || (!use_dflash && !overtone_dir))) {
        fprintf(stderr,"--draft-vocab requires DFlash2 or OVERTONE generation and at least 4096 rows\n");
        return 1;
    }
    if (cfg.snapshot) {
        if (inspect) return inspect_qwen4(cfg.weights,cfg.draft,cfg.tokenizer,cfg.token);
        if (!quiet) fprintf(stderr,"Qwen4 context: %d tokens\n",q_context);
        if (!quiet && cfg.tensor_cores)
            fprintf(stderr,"Qwen4 Tensor Cores: BF16 mixer and DeltaNet inputs, 1760 MiB of tiles. Answers can change.\n");
        if (q4gguf ? q4_gguf(cfg.weights,0) : q_load(cfg.weights)) { fprintf(stderr,"Cannot load Qwen4 target\n"); return 1; }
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
        if (q_output_allowed && q_filter_pages()) return 1;
        if (!q4gguf && qtoken_load(cfg.tokenizer,q_vocab(),q_eos())) {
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
            if (!quiet && !rc) fprintf(stderr,"Qwen4 CUDA: BF16, NVFP4 and recurrent attention on device 0\n");
        } else {
            if (q4gguf && cfg.device==DEVICE_HIP) {
                if (q4_enable_hip(hip_library(1),cfg.workers,quiet)) return 1;
            } else if (cfg.device==DEVICE_HIP) {
                // The native gfx1030 path needs only the HIP runtime.
                // With the plugin, also offload packed expert projections.
                HipProject (*init)(void)=cfllm_hip_init;
                Linear packed=NULL;
                if (hip_plugin_present()) {
                    void *lib=hip_library(1);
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
                if (q4gguf && (mlx || !access("build/q4-mlx.dylib",R_OK))) {
                    if (q4_enable_mlx()) return 1;
                    if (!quiet) fprintf(stderr,"Qwen4 GGUF: MLX Metal projections and routed experts\n");
                }
                void *lib=dlopen("build/qscore.dylib",RTLD_NOW);
                if (!lib) { fprintf(stderr,"Cannot load Qwen4 Metal backend (make metal): %s\n",dlerror()); return 1; }
                const QMetal *(*init)(void)=dlsym(lib,"qscore_metal_init");
                if (!init || q_metal(init(),dlsym(lib,"qscore_metal_tile"))) {
                    fprintf(stderr,"Cannot initialize Qwen4 Metal scoring\n");
                    return 1;
                }
                if (!quiet) fprintf(stderr,"Qwen4 Metal index scoring from 65536 tokens\n");
            }
        }
        if (automatic) cfg.threads=cli_auto_threads(cfg.threads,run || q_on_cuda() ? 1 : cfg.workers);
        q_threads(cfg.threads);
        if (auto_draft && (mtp!=0 || cfg.dflash))
            use_dflash=auto_dflash(run,limit ? limit : 16);
        if (overtone_dir) {
            if (!bd_width) bd_width=8;
            if (adapter && q_overtone_refiner(adapter,bd_width)) {
                fprintf(stderr,"Expected a trained Qwen4 OVERTONE adapter for block size %d\n",bd_width);
                return 1;
            }
            if (q_overtone_load(overtone_dir,bd_width)) {
                fprintf(stderr,"OVERTONE requires the full Qwen4 CUDA snapshot and both adapter files. Run cfllm pull overtone.\n");
                return 1;
            }
        } else if (use_mtp) {
            if (q_mtp_load()) {
                fprintf(stderr,"MTP requires the full Qwen4 target with one BF16 prediction layer\n");
                return 1;
            }
        } else if (use_dflash && dflash_load(cfg.draft)) {
            if (!auto_draft) {
                fprintf(stderr,"Incompatible or missing Qwen4 DFlash2 checkpoint\n");
                return 1;
            }
            if (!quiet) fprintf(stderr,"Auto: incompatible DFlash2 checkpoint, continuing without it\n");
            use_dflash=0;
        }
        if ((use_dflash || overtone_dir) && (draft_vocab || cfg.draft_vocab)) {
            int target=q_vocab_limit ? q_vocab_limit : q_vocab();
            int rows=vocab_budget(draft_vocab ? draft_vocab : cfg.draft_vocab,q_vocab());
            q_draft_vocab_limit=rows<target ? rows : target;
            if (!quiet) fprintf(stderr,"%s vocabulary: %d rows, target: %d rows\n",
                               overtone_dir ? "OVERTONE" : "DFlash2",q_draft_vocab_limit,target);
        }
        double setup=seconds()-setup_start;
        if (bench_stats) bench_stats->load_s=setup;
        if (automatic && !quiet)
            fprintf(stderr,"Qwen4 setup: %.3f s before prefill, %s, up to %d CPU threads, %s\n",
                    setup,q_backend(),cfg.threads,overtone_dir ? "OVERTONE" : use_mtp ? "MTP" : use_dflash ? "DFlash2" : "no draft model");
        if (console) return converse(console,LOCAL_QWEN,16);
        if (run) return q_run(argv[3],limit ? limit : 16,&cfg.sampling);
        if (warmup<0) warmup=automatic ? q_on_cuda() : cfg.warmup;
    }
    if (cfg.gptoss) {
        if (inspect) return inspect_gptoss(cfg.weights);
        if (expert_policy.active && cfg.device!=DEVICE_CUDA && cfg.device!=DEVICE_HIP) {
            fprintf(stderr,"Expert selection on GPT-OSS requires CUDA or HIP\n"); return 1;
        }
        if ((run || !cfg.count) && (cfg.device==DEVICE_HIP || cfg.device==DEVICE_CUDA)) {
            if ((!run && cfg.workers!=1) || (cfg.reasoning_effort[0] &&
                strcmp(cfg.reasoning_effort,"none") && strcmp(cfg.reasoning_effort,"off")) ||
                cfg.max_reasoning_tokens>0) {
                fprintf(stderr,"GPT-OSS CUDA/HIP uses one worker and the direct final channel\n");
                return 1;
            }
            if (gpt_start(cfg.weights,cfg.device,cfg.context,vocab)) return 1;
            if (console) return converse(console,LOCAL_GPT,512);
            if (run) return gpt_run(argv[3],limit ? limit : 512,&cfg.sampling);
        } else if (run || !cfg.count) {
            if (cfg.device!=DEVICE_METAL || (!run && cfg.workers!=1)) {
                fprintf(stderr,"Native GPT-OSS requires CUDA, HIP or Metal and one worker\n");
                return 1;
            }
            if (chat && console) {
                // Reserve most of the turn for visible text, even with a small -n.
                if (!*cfg.reasoning_effort && cfg.context>=256) set_gpt_effort(&cfg,"low");
                if (cfg.max_reasoning_tokens<0) {
                    int budget=limit ? limit : cfg.context<1024 ? cfg.context/2 : 512;
                    int cap=!strcmp(cfg.reasoning_effort,"high") ? 512 :
                            !strcmp(cfg.reasoning_effort,"medium") ? 256 : 64;
                    if (budget<16) cap=0;
                    else if (cap>budget/2) cap=budget/2;
                    cfg.max_reasoning_tokens=cap;
                }
            }
            if (metal_open(warmup || chat,vocab)) return 1;
            if (console) {
                if (!metal_console) { fprintf(stderr,"Rebuild GPT-OSS chat with make metal\n"); return 1; }
                console->metal=metal_console;
                console->prepare_next=prepare_next;
                console->keep_warm=keep_warm;
                console->idle=cfg.idle;
                return converse(console,LOCAL_GPT,512);
            }
            if (run) return metal_chat(-1,argv[3],limit ? limit : 512,NULL)!=0;
            if (!quiet) fprintf(stderr,"Native GPT-OSS 20B on Metal, %d tokens\n",cfg.context);
        } else if (!quiet) fprintf(stderr,"GPT-OSS reference via Ollama on port %d\n",cfg.upstream[0]);
    }
    if (inspect && cfg.count) {
        printf("port=%d workers=%d",cfg.port,cfg.workers);
        for (int i=0;i<cfg.count;i++) {
            if (cfg.strategy) printf(" backend=%s",cfg.providers[i].name);
            else printf(" upstream_port=%d",cfg.upstream[i]);
        }
        puts("");
        return 0;
    }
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
    if (inspect) {
        puts("model=stories260K weights=FP32 layers=5 vocab=512 context=512");
        return 0;
    }
    if (adapter && load_story_adapter(adapter)) return 1;
    int local_story=!cfg.snapshot && !cfg.gptoss && !cfg.count;
    if (local_story && cfg.device==DEVICE_HIP) {
        void *lib=hip_library(1);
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
        int rc=1;
        if (console) {
            console->story=state;
            rc=converse(console,LOCAL_STORY,64);
            goto done;
        }
        double start=seconds();
        int prompt=stories_begin(state,argv[3]);
        if (prompt<0) goto done;
        double first=seconds();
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
        bench_tokens(prompt,generated,start,first,seconds());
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
