#include "local.h"
#include "timing.h"
#include "models/qgenerate.h"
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

// A byte-level token may stop in the middle of a UTF-8 scalar. Hold up
// to three unfinished bytes for the next SSE event.
static int utf8_piece(char *data, int n, int final) {
    int pos=0;
    while (pos<n) {
        unsigned char c=data[pos];
        int width=1;
        if (c>=194 && c<=223) width=2;
        else if (c>=224 && c<=239) width=3;
        else if (c>=240 && c<=244) width=4;
        else if (c>=128) data[pos]='?';
        if (pos+width>n && !final) break;
        int valid=pos+width<=n;
        for (int i=1; valid && i<width; i++)
            if ((data[pos+i]&192)!=128) valid=0;
        if (valid && width>2) {
            unsigned char b=data[pos+1];
            if ((c==224 && b<160) || (c==237 && b>=160) ||
                (c==240 && b<144) || (c==244 && b>=144)) valid=0;
        }
        if (!valid) { data[pos]='?'; width=1; }
        pos+=width;
    }
    return pos;
}

static int chunk(int fd, int chat, const char *model, long id, const char *text, const char *finish) {
    char data[1536];
    const char *kind = chat ? "chat.completion.chunk" : "text_completion";
    const char *field = chat ? "\"delta\":{\"content\":\"" : "\"text\":\"";
    const char *close = chat ? "\"}" : "\"";
    int n = snprintf(data,sizeof(data),
        "data: {\"id\":\"cmpl-%ld\",\"object\":\"%s\",\"created\":%ld,\"model\":\"%s\","
        "\"choices\":[{\"index\":0,%s%s%s,\"finish_reason\":%s}]}\n\n",
        id,kind,id/1000000,model,field,text,close,finish);
    return n<0 || n>=sizeof(data) || send_all(fd,data,n);
}

void local_reply(int client, Story *s, char *json, int chat, const Sampling *defaults) {
    Request req;
    req.qwen=!s;
    const char *model=req.qwen ? "qwen4" : "stories260K";
    req.sampling=*defaults;
    if (parse_local(json,chat,&req)) {
        fail(client,400,"Expected the loaded model, a prompt or one user message, and valid sampling options");
        return;
    }
    double start=seconds();
    QGeneration g;
    int prompt;
    if (req.qwen) prompt=q_begin(&g,req.prompt,chat,req.limit,&req.sampling);
    else {
        s->sampling=req.sampling;
        s->limit=req.limit;
        s->stream=req.stream;
        prompt=stories_begin(s,req.prompt);
    }
    if (prompt==-2) { fail(client,500,"Model evaluation failed"); return; }
    if (prompt<0) { fail(client,400,"Invalid prompt or context exceeds 512 tokens"); return; }
    struct timespec now;
    clock_gettime(CLOCK_REALTIME,&now);
    long id = now.tv_sec*1000000L + now.tv_nsec/1000;
    const char *headers = req.stream ?
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" :
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
    if (send_text(client,headers)) { if (req.qwen) q_end(&g); return; }
    char text[512*128*6+1], raw[136], escaped[136*6+1];
    text[0]=0;
    int used=0, generated=0, pending=0;
    const char *finish="\"length\"";
    int limit=req.limit;
    if (limit>513-prompt) limit=513-prompt;
    while (generated<limit) {
        char story_piece[8];
        const char *piece=story_piece;
        int token=req.qwen ? q_next(&g,&piece) : stories_next(s,story_piece);
        if (token<0) { if (req.qwen) q_end(&g); return; }
        if (!token) finish="\"stop\"";
        else {
            if (!req.qwen && token<259 && (token==3 || (unsigned char)piece[0]>=128))
                piece="\xef\xbf\xbd";
            strcpy(raw+pending,piece);
            pending+=strlen(piece);
            generated++;
        }
        int complete=utf8_piece(raw,pending,!token || generated==limit);
        if (complete) {
            char carry[4];
            pending-=complete;
            memcpy(carry,raw+complete,pending);
            raw[complete]=0;
            int n=quote_piece(escaped,raw);
            memcpy(raw,carry,pending);
            if (req.stream) {
                if (chunk(client,chat,model,id,escaped,"null")) {
                    if (req.qwen) q_end(&g);
                    return;
                }
            } else {
                memcpy(text+used,escaped,n+1);
                used+=n;
            }
        }
        if (!token) break;
    }
    const char *label=chat ? "chat" : "completion";
    if (s && s->cuda) label=chat ? "chat (CUDA)" : "completion (CUDA)";
    if (req.qwen) {
        q_report(&g,label);
        q_end(&g);
    } else report_rate(label,start,generated);
    if (req.stream) {
        if (!chunk(client,chat,model,id,"",finish)) send_text(client,"data: [DONE]\n\n");
        return;
    }
    char info[512];
    snprintf(info,sizeof(info),"{\"id\":\"cmpl-%ld\",\"object\":\"%s\",\"created\":%ld,"
        "\"model\":\"%s\",\"choices\":[{\"index\":0,%s", id,
        chat ? "chat.completion" : "text_completion",now.tv_sec,model,
        chat ? "\"message\":{\"role\":\"assistant\",\"content\":\"" : "\"text\":\"");
    if (send_text(client,info) || send_all(client,text,used)) return;
    snprintf(info,sizeof(info),"%s,\"finish_reason\":%s}],\"usage\":{\"prompt_tokens\":%d,"
        "\"completion_tokens\":%d,\"total_tokens\":%d}}\n",
        chat ? "\"}" : "\"",finish,prompt,generated,prompt+generated);
    send_text(client,info);
}
