#include "local.h"
#include "timing.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

static int send_text(int fd, const char *s) {
    return send_all(fd, s, strlen(s));
}

static int quote_piece(char *out, const char *s) {
    int n = 0;
    while (*s) {
        unsigned char c = *s++;
        if (c < 32) n += snprintf(out+n, 7, "\\u%04x", (unsigned)c);
        else {
            if (c == '"' || c == '\\') out[n++] = '\\';
            out[n++] = c;
        }
    }
    out[n] = 0;
    return n;
}

static int chunk(int fd, int chat, long id, const char *text, const char *finish) {
    char data[768];
    const char *kind = chat ? "chat.completion.chunk" : "text_completion";
    const char *field = chat ? "\"delta\":{\"content\":\"" : "\"text\":\"";
    const char *close = chat ? "\"}" : "\"";
    int n = snprintf(data,sizeof(data),
        "data: {\"id\":\"cmpl-%ld\",\"object\":\"%s\",\"created\":%ld,\"model\":\"stories260K\","
        "\"choices\":[{\"index\":0,%s%s%s,\"finish_reason\":%s}]}\n\n",
        id,kind,id/1000000,field,text,close,finish);
    return send_all(fd,data,n);
}

void local_reply(int client, Story *s, char *json, int chat, const Sampling *defaults) {
    Request req;
    req.sampling=*defaults;
    if (parse_local(json,chat,&req)) {
        fail(client,400,"Expected stories260K, a prompt or one user message, and valid sampling options");
        return;
    }
    s->sampling=req.sampling;
    double start=seconds();
    int prompt = stories_begin(s,req.prompt);
    if (prompt < 0) { fail(client,400,"Prompt exceeds 512 tokens"); return; }
    struct timespec now;
    clock_gettime(CLOCK_REALTIME,&now);
    long id = now.tv_sec*1000000L + now.tv_nsec/1000;
    const char *headers = req.stream ?
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" :
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
    if (send_text(client,headers)) return;
    char text[512*42+1];
    text[0] = 0;
    int used = 0, generated = 0;
    const char *finish = "\"length\"";
    while (generated < req.limit && s->position <= 512) {
        char piece[8], escaped[43];
        int token = stories_next(s,piece);
        if (!token) { finish = "\"stop\""; break; }
        if (token < 259 && (token == 3 || (unsigned char)piece[0] >= 128))
            strcpy(piece,"\xef\xbf\xbd");
        int n = quote_piece(escaped,piece);
        if (req.stream) {
            if (chunk(client,chat,id,escaped,"null")) return;
        } else {
            memcpy(text+used,escaped,n+1);
            used += n;
        }
        generated++;
    }
    report_rate(chat ? "chat" : "completion",start,generated);
    if (req.stream) {
        if (!chunk(client,chat,id,"",finish)) send_text(client,"data: [DONE]\n\n");
        return;
    }
    char info[512];
    snprintf(info,sizeof(info),"{\"id\":\"cmpl-%ld\",\"object\":\"%s\",\"created\":%ld,"
        "\"model\":\"stories260K\",\"choices\":[{\"index\":0,%s", id,
        chat ? "chat.completion" : "text_completion",now.tv_sec,
        chat ? "\"message\":{\"role\":\"assistant\",\"content\":\"" : "\"text\":\"");
    if (send_text(client,info) || send_all(client,text,used)) return;
    snprintf(info,sizeof(info),"%s,\"finish_reason\":%s}],\"usage\":{\"prompt_tokens\":%d,"
        "\"completion_tokens\":%d,\"total_tokens\":%d}}\n",
        chat ? "\"}" : "\"",finish,prompt,generated,prompt+generated);
    send_text(client,info);
}
