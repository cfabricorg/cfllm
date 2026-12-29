// Flash uses the same JSON escaping, SSE, tool result and usage framing
// as the other local decoders. This file is included by local.c.
#include "fsession.h"
#include "json.h"
#include <poll.h>

static int flash_number(Json *j,const char *key,double *value) {
    size_t i=json_get(j,1,key);
    if (!i) return 0;
    const char *s=j->text+j->tokens[i].start;
    char *end;
    *value=strtod(s,&end);
    return end!=s && end==j->text+j->tokens[i].end ? 1 : -1;
}

static int flash_input(FlashSession *q,Json *j,int chat,int think,int cap) {
    FlashTokens *t=q->engine->tokens;
    if (cap<1) return -1;
    if (!chat) {
        char *raw=json_string(j,json_get(j,1,"prompt"));
        if (!raw) return -1;
        int n=ft_raw(t,raw,q->prompt,cap);
        free(raw);
        return n;
    }
    size_t list=json_get(j,1,"messages");
    if (!json_is(j,list,'[')) return -1;
    FlashMessage *messages=calloc(1024,sizeof(FlashMessage));
    if (!messages) return -1;
    int n=-1,count=0;
    for (size_t i=json_first(j,list);i;i=json_next(j,list,i)) {
        if (count==1024) goto done;
        FlashMessage *m=messages+count++;
        m->role=json_string(j,json_get(j,i,"role"));
        m->body=json_string(j,json_get(j,i,"content"));
        if (!m->role || !m->body) goto done;
    }
    n=ft_messages(t,messages,count,think,q->prompt,cap);
done:
    for (int i=0;i<count;i++) { free((void *)messages[i].role); free((void *)messages[i].body); }
    free(messages);
    return n;
}

// Limit input to emit() to 128 complete UTF-8 bytes at a time even for
// long whitespace tokens or an entire JSON answer from the guide.
static int flash_emit(Output *o,const char *piece,char *tail,int *pending,int final) {
    size_t left=strlen(piece);
    do {
        int n=128-*pending;
        if (left<n) n=left;
        memcpy(tail+*pending,piece,n);
        *pending+=n; piece+=n; left-=n;
        int cut=utf8_piece(tail,*pending,final && !left);
        char saved=tail[cut];
        tail[cut]=0;
        if (cut && emit(o,tail)) return 1;
        tail[cut]=saved;
        *pending-=cut;
        memmove(tail,tail+cut,*pending);
    } while (left);
    return 0;
}

// Some templates spell reasoning delimiters as ordinary BPE pieces.
// Retain a possible delimiter prefix across tokens and streamed chunks.
static int flash_tagged(Output *o,const char *piece,int reka,char *held,char *tail,int *pending) {
    char buf[544];
    size_t n=strlen(held)+strlen(piece);
    if (n>=sizeof(buf)) return 1;
    strcpy(buf,held);
    strcat(buf,piece);
    held[0]=0;
    char *p=buf;
    while (*p) {
        const char *tag=reka ? (o->thinking ? "</reasoning>" : "<reasoning>") :
                               (o->thinking ? "</think>" : "<think>");
        char *mark=strstr(p,tag);
        if (!mark) {
            char *last=strrchr(p,'<');
            if (last && !strncmp(last,tag,strlen(last))) {
                strcpy(held,last);
                *last=0;
            }
            return flash_emit(o,p,tail,pending,0);
        }
        *mark=0;
        if (flash_emit(o,p,tail,pending,1)) return 1;
        o->thinking=!o->thinking;
        p=mark+strlen(tag);
    }
    return 0;
}

void flash_reply(int client,FlashSession *q,char *body,int chat,int think,const Sampling *defaults,char **answer) {
    Json j={0};
    Output o={0};
    o.answer=answer;
    Sampling sampling=*defaults;
    o.fd=client;
    o.chat=chat;
    int cap=q->state.cap,limit=chat ? 512 : 16;
    if (limit>cap/2) limit=cap/2;
    if (!json_parse(&j,body) || !json_is(&j,1,'{')) goto invalid;
    char *name=json_string(&j,json_get(&j,1,"model"));
    int ok=name && !strcmp(name,"flash");
    free(name);
    if (!ok) { fail(client,404,"This model is served as flash"); goto done; }
    size_t stream=json_get(&j,1,"stream"),enabled=json_get(&j,1,"enable_thinking");
    if (stream && !json_is(&j,stream,'t') && !json_is(&j,stream,'f')) goto invalid;
    o.stream=json_is(&j,stream,'t');
    if (enabled) {
        if (!json_is(&j,enabled,'t') && !json_is(&j,enabled,'f')) goto invalid;
        think=json_is(&j,enabled,'t');
    }
    if (!chat || sampling.guide) think=0;
    int usage=json_is(&j,json_get(&j,json_get(&j,1,"stream_options"),"include_usage"),'t');
    const char *keys[]={"temperature","top_p","top_k","seed"};
    for (int i=0;i<4;i++) {
        double x;
        int has=flash_number(&j,keys[i],&x);
        if (has<0 || (has && set_sampling(&sampling,i,x))) goto invalid;
    }
    double v;
    int has=flash_number(&j,"max_tokens",&v);
    if (has<0 || json_get(&j,1,"stop")) goto invalid;
    if (json_get(&j,1,"max_completion_tokens")) {
        if (has || flash_number(&j,"max_completion_tokens",&v)!=1) goto invalid;
        has=1;
    }
    if (has) {
        if (!(v>=1 && v<cap && v==(int)v)) goto invalid;
        limit=v;
    }
    int prompt=flash_input(q,&j,chat,think,cap-limit);
    if (prompt<1) goto invalid;
    double start=seconds();
    int status=fs_begin(q,prompt,&sampling,client);
    if (status) {
        if (status==1) fail(client,500,"Flash evaluation failed");
        goto done;
    }
    if (worker_memory && !q->state.image)
        cf_lookup_begin(&q->lookup,worker_memory,q->prompt,prompt);
    double first=seconds(),last=first;
    struct timespec now;
    clock_gettime(CLOCK_REALTIME,&now);
    snprintf(o.header,sizeof(o.header),"{\"id\":\"cmpl-%ld-%ld\",\"object\":\"%s\",\"created\":%ld,\"model\":\"flash\",",
             now.tv_sec,now.tv_nsec,chat ? (o.stream ? "chat.completion.chunk" : "chat.completion") : "text_completion",now.tv_sec);
    if (!answer && send_text(client,o.stream ?
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n" :
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n")) goto done;
    FlashTokens *t=q->engine->tokens;
    int f=q->engine->model.shape->family;
    o.thinking=think && (f==FLASH_GLM || f==FLASH_HYBRID);
    int generated=0,reason=0,pending=0,complete=0;
    char tail[129]={0},held[16]={0};
    FlashTurn turn={0};
    const char *finish="\"length\"";
    while (generated<limit) {
        if (ft_stop(t,q->token)) { finish="\"stop\""; complete=1; break; }
        cf_lookup_emit(&q->lookup,q->token);
        generated++;
        last=seconds();
        int mark=chat ? ft_think(t,q->token) : 0;
        if (sampling.guide) {
            if (guide_done(sampling.guide)) {
                int call=0;
                char *value=guide_result(sampling.guide,o.stream,&call);
                if (!value) goto done;
                int bad=call ? send_call(&o,value) : flash_emit(&o,value,tail,&pending,1);
                if (call) o.count+=call-1;
                free(value);
                if (bad) goto done;
                finish=call ? "\"tool_calls\"" : "\"stop\"";
                break;
            }
        } else if (mark) {
            if (flash_emit(&o,"",tail,&pending,1)) goto done;
            o.thinking=mark>0;
        } else if (chat && (f==FLASH_REKA || f==FLASH_SKY)) {
            int before=o.thinking;
            const char *piece=ft_piece(t,q->token);
            if (f==FLASH_REKA) piece=ft_reka_turn(&turn,piece);
            if (flash_tagged(&o,piece,f==FLASH_REKA,held,tail,&pending)) goto done;
            if (before || o.thinking) reason++;
            if (turn.stop) { finish="\"stop\""; complete=1; break; }
        } else {
            if (o.thinking) reason++;
            if (flash_emit(&o,ft_piece(t,q->token),tail,&pending,0)) goto done;
        }
        struct pollfd fd={client,0,0};
        if (client>=0 && poll(&fd,1,0)>0 && (fd.revents&(POLLERR|POLLHUP))) goto done;
        if (generated<limit && fs_next(q,limit-generated)) goto done;
    }
    if (flash_emit(&o,held,tail,&pending,0) || flash_emit(&o,turn.held,tail,&pending,1)) goto done;
    if (answer && (putchar('\n')==EOF || fflush(stdout))) goto done;
    if (answer) report_rate("chat",start,generated);
    GenerationTiming timing;
    generation_timing(&timing,prompt,q->cached,generated,0,start,first,last);
    if (!finish_reply(&o,prompt,generated,reason,finish,usage,&timing) && complete)
        cf_lookup_finish(&q->lookup);
    goto done;
invalid:
    fail(client,400,"Invalid Flash request, unsupported input or context exceeded");
done:
    free(o.reason.data);
    free(o.text.data);
    free(o.calls.data);
    json_free(&j);
}
