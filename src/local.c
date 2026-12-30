#include "models/diffusion.h"
#include "models/inkling.h"
#include "local.h"
#include "prediction.h"
#include "models/g4chat.h"
#include "models/fsession.h"
#include "models/g4profile.h"
#include "models/gptrun.h"
#include "models/qwen3.h"
#include "guide.h"
#include "timing.h"
#include "models/qgenerate.h"
#include "models/qchat.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

// Each local HTTP worker serves a single checkpoint. Keep the bounded
// history private to this worker and skip all non-generation requests.
static _Thread_local CfMemory *worker_memory;

static int flash_seed(FlashSession *q,TrainChat *row,int turn) {
    const char *roles[]={"system","user","assistant","tool"};
    FlashMessage *messages=malloc(turn*sizeof(FlashMessage));
    if (!messages) return 1;
    for (int i=0;i<turn;i++) {
        const TrainMessage *m=row->items+i;
        messages[i]=(FlashMessage){roles[m->role],m->content};
    }
    FlashTokens *tokens=q->engine->tokens;
    int cap=q->state.cap;
    int start=ft_messages(tokens,messages,turn,0,q->prompt,cap);
    free(messages);
    if (start<1 || start>=cap) return 1;
    int n=ft_continuation(tokens,row->items[turn].content,q->prompt+start,cap-start);
    if (n<1) return 1;
    cf_memory_seed(worker_memory,q->prompt,start,n);
    return 0;
}

typedef struct { int model; FlashSession *flash; } WorkerSeed;

static int seed_reply(void *ctx,TrainChat *row,int turn) {
    WorkerSeed *seed=ctx;
    if (seed->model==LOCAL_QWEN) {
        QTokens t={0};
        int start;
        int bad=q_tokens(&t,q_context) || q_chat_example(&t,row->j.text,turn,&start);
        if (!bad) cf_memory_seed(worker_memory,t.ids,start,t.count-start);
        q_tokens_free(&t);
        return bad;
    }
    // These workers receive tool requests after gateway rewriting.
    // Plain text uses their own templates and never a teacher token ID.
    if (row->tools || row->calls || row->results) {
        fprintf(stderr,"Flash and GPT-OSS imports require text-only conversations\n");
        return 1;
    }
    if (seed->model==LOCAL_GPT) return gpt_seed_example(worker_memory,row,turn);
    return flash_seed(seed->flash,row,turn);
}

int local_learn(int model,FlashSession *flash,int online,const char *examples) {
    WorkerSeed seed={model,flash};
    worker_memory=cf_memory_open(online);
    return !worker_memory || (examples && train_examples(examples,seed_reply,&seed));
}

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

typedef struct {
    char *data;
    size_t used, capacity;
} Buffer;

static int append(Buffer *b,const char *s) {
    size_t n=strlen(s);
    if (b->used+n+1>b->capacity) {
        size_t cap=2*(b->used+n+1);
        char *p=realloc(b->data,cap);
        if (!p) return 1;
        b->capacity=cap;
        b->data=p;
    }
    memcpy(b->data+b->used,s,n+1);
    b->used+=n;
    return 0;
}

typedef struct {
    int fd, chat, stream, thinking, calling, count;
    // A terminal turn streams visible text and transfers it to history
    // only after decoding succeeds. HTTP replies use fd instead.
    char **answer;
    Buffer text, reason, calls, function;
    char header[256];
} Output;

static int event(Output *o,const char *field,const char *value,const char *finish) {
    const char *part=o->chat ? "\"delta\":{" : "";
    const char *end=o->chat ? "}" : "";
    char data[1536];
    int n=snprintf(data,sizeof(data),"data: %s\"choices\":[{\"index\":0,%s%s%s%s,\"finish_reason\":%s}]}\n\n",
                   o->header,part,field,value,end,finish);
    return n<0 || n>=sizeof(data) || send_all(o->fd,data,n);
}

static int emit(Output *o,const char *raw) {
    if (o->calling) return append(&o->function,raw);
    if (o->answer) {
        if (o->thinking) return 0;
        return append(&o->text,raw) || fputs(raw,stdout)<0 || fflush(stdout);
    }
    char escaped[136*6+3];
    int n=quote_piece(escaped+1,raw);
    if (!o->stream) return append(o->thinking ? &o->reason : &o->text,escaped+1);
    escaped[0]=escaped[n+1]='"';
    escaped[n+2]=0;
    const char *field=o->thinking ? "\"reasoning_content\":" : o->chat ? "\"content\":" : "\"text\":";
    return event(o,field,escaped,"null");
}

static int send_call(Output *o,const char *call) {
    if (o->answer) return 1;
    int bad=0;
    if (o->stream) {
        bad=send_text(o->fd,"data: ") || send_text(o->fd,o->header) ||
            send_text(o->fd,"\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[") ||
            send_text(o->fd,call) || send_text(o->fd,"]},\"finish_reason\":null}]}\n\n");
    } else bad=(o->count && append(&o->calls,",")) || append(&o->calls,call);
    o->count++;
    return bad;
}

// Incomplete, malformed or unadvertised calls remain inert text.
static int end_call(Output *o,QChat *chat,long id,int complete) {
    o->calling=0;
    char *copy=complete && o->function.data ? strdup(o->function.data) : NULL;
    char *call=copy ? q_tool_call(chat,copy,id,o->count,o->stream) : NULL;
    free(copy);
    int bad=0;
    if (call) {
        bad=send_call(o,call);
        free(call);
    } else {
        bad=emit(o,"<tool_call>");
        for (size_t i=0; !bad && i<o->function.used;) {
            char part[129];
            size_t n=o->function.used-i;
            if (n>128) n=128;
            while (n && (o->function.data[i+n]&192)==128) n--;
            if (!n) return 1;
            memcpy(part,o->function.data+i,n);
            part[n]=0;
            bad=emit(o,part);
            i+=n;
        }
        if (!bad && complete) bad=emit(o,"</tool_call>");
    }
    o->function.used=0;
    if (o->function.data) o->function.data[0]=0;
    return bad;
}

static int finish_reply(Output *o,int prompt,int generated,int reasoning,const char *finish,
        int usage,const GenerationTiming *t) {
    if (o->answer) {
        if (bench_stats) {
            bench_stats->generated=generated;
            bench_stats->timing=*t;
            bench_stats->cached=prompt-t->prompt_n;
        }
        if (!o->text.used) {
            fprintf(stderr,"No visible reply. Try increasing -n.\n");
            return 1;
        }
        *o->answer=o->text.data;
        o->text.data=NULL;
        return 0;
    }
    char counts[512];
    snprintf(counts,sizeof(counts),"\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
             "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
             "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
             "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.3f,\"predicted_n\":%d,"
             "\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f}}",
             prompt,generated,prompt+generated,prompt-t->prompt_n,reasoning,t->prompt_n,t->prompt_ms,
             t->predicted_n,t->predicted_ms,t->predicted_per_second);
    int fd=o->fd;
    if (o->stream) {
        if (event(o,o->chat ? "\"content\":" : "\"text\":","\"\"",finish)) return 1;
        if (usage && (send_text(fd,"data: ") || send_text(fd,o->header) || send_text(fd,"\"choices\":[],") ||
                      send_text(fd,counts) || send_text(fd,"\n\n"))) return 1;
        return send_text(fd,"data: [DONE]\n\n");
    }
    if (send_text(fd,o->header) || send_text(fd,"\"choices\":[{\"index\":0,") ||
        send_text(fd,o->chat ? "\"message\":{\"role\":\"assistant\",\"content\":\"" : "\"text\":\"") ||
        send_text(fd,o->text.data ? o->text.data : "") || send_text(fd,"\"")) return 1;
    if (o->reason.used && (send_text(fd,",\"reasoning_content\":\"") ||
        send_text(fd,o->reason.data) || send_text(fd,"\""))) return 1;
    if (o->count && (send_text(fd,",\"tool_calls\":[") || send_text(fd,o->calls.data) ||
        send_text(fd,"]"))) return 1;
    if ((o->chat && send_text(fd,"}")) || send_text(fd,",\"finish_reason\":") ||
        send_text(fd,finish) || send_text(fd,"}],") || send_text(fd,counts)) return 1;
    return send_text(fd,"\n");
}

static void generate(Output *o,Story *s,QGeneration *g,QChat *chat,G4Chat *gc,Request *req,int prompt,double start) {
    int qwen3=req->model==LOCAL_QWEN3;
    int gpt=req->model==LOCAL_GPT;
    int gemma=req->model==LOCAL_GEMMA4;
    int qwen=req->model==LOCAL_QWEN;
    int ink=req->model==LOCAL_INK;
    double first=seconds(), last=first;
    struct timespec now;
    clock_gettime(CLOCK_REALTIME,&now);
    long id=now.tv_sec*1000000L+now.tv_nsec/1000;
    const char *kind=o->chat ? (req->stream ? "chat.completion.chunk" : "chat.completion") : "text_completion";
    snprintf(o->header,sizeof(o->header),"{\"id\":\"cmpl-%ld\",\"object\":\"%s\",\"created\":%ld,\"model\":\"%s\",",
             id,kind,now.tv_sec,local_name(req->model));
    const char *headers = req->stream ?
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" :
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
    int deferred=gemma && !o->stream && !o->answer;
    if (!o->answer && !deferred && send_text(o->fd,headers)) return;
    char raw[136];
    int generated=0, pending=0, reasoning=0;
    int complete_reply=0,invalid_call=0;
    const char *finish="\"length\"";
    int limit=ink || gpt || gemma || qwen3 ? req->limit : (s ? 512 : q_context)+1-prompt;
    if (limit>req->limit) limit=req->limit;
    while (generated<limit) {
        char buffer[G4_PIECE];
        const char *piece=buffer;
        int marker=-1;
        int token=ink ? ink_next(&piece,&marker,&req->sampling,limit-generated) : gemma ? g4_next_id() : gpt ? gpt_next(&piece) :
                  qwen3 ? q3_next(&piece) : s ? stories_next(s,buffer) : q_next(g,&piece);
        if (gemma) {
            char *call=NULL;
            int kind=token>0 ? g4_chat_token(gc,token,1,o->stream,&call) : 0;
            if (token<0 || kind<0 || (!token && !g4_chat_complete(gc))) {
                if (deferred || o->answer) fail(o->fd,500,"Invalid or incomplete Gemma 4 assistant output");
                else send_text(o->fd,"data: {\"error\":{\"message\":\"Invalid Gemma 4 output\"}}\n\ndata: [DONE]\n\n");
                return;
            }
            if (kind) {
                generated++;
                last=seconds();
                if (call) {
                    int bad=send_call(o,call);
                    free(call);
                    if (bad) return;
                }
                continue;
            }
            if (token && g4_piece(gc->tokenizer,token,buffer)<0) return;
        }
        if (token<0) return;
        if (req->sampling.guide) {
            if (!token) break;
            generated++;
            if (!qwen) last=seconds();
            if (!guide_done(req->sampling.guide)) continue;
            int call;
            char *value=guide_result(req->sampling.guide,o->stream,&call);
            if (!value) break;
            int bad=0;
            if (call) { bad=send_call(o,value); o->count+=call-1; }
            else {
                for (size_t i=0;value[i] && !bad;) {
                    char chunk[129];
                    size_t n=strnlen(value+i,128);
                    while (n && (value[i+n]&192)==128) n--;
                    if (!n) { bad=1; break; }
                    memcpy(chunk,value+i,n); chunk[n]=0;
                    bad=emit(o,chunk);
                    i+=n;
                }
            }
            free(value);
            if (bad) return;
            finish="\"stop\"";
            break;
        }
        if (!token) {
            finish="\"stop\"";
            complete_reply=!o->calling;
        }
        else {
            generated++;
            if (!qwen) last=seconds();
            if ((qwen || qwen3) && o->chat) {
                int current=qwen3 ? token-1 : g->token;
                if (o->thinking && current==q_control(Q_THINK_END)) marker=Q_THINK_END;
                else if (chat->tools && !o->thinking && !o->calling && current==q_control(Q_CALL)) marker=Q_CALL;
                else if (o->calling && current==q_control(Q_CALL_END)) marker=Q_CALL_END;
            }
            if ((gemma && !piece[0]) || (s && token<259 && (token==3 || (unsigned char)piece[0]>=128)))
                piece="\xef\xbf\xbd";
            if (marker<0) {
                if (o->thinking) reasoning++;
                strcpy(raw+pending,piece);
                pending+=strlen(piece);
            }
        }
        int complete=utf8_piece(raw,pending,!token || marker>=0 || generated==limit);
        if (complete) {
            char carry[4];
            pending-=complete;
            memcpy(carry,raw+complete,pending);
            raw[complete]=0;
            if (emit(o,raw)) return;
            memcpy(raw,carry,pending);
        }
        if (!token) break;
        if (marker==Q_THINK && o->chat) o->thinking=1;
        if (marker==Q_THINK_END) o->thinking=0;
        if (marker==Q_CALL) o->calling=1;
        if (marker==Q_CALL_END) {
            int before=o->count;
            if (end_call(o,chat,id,1)) return;
            if (o->count==before) invalid_call=1;
            if ((chat->serial && o->count) || o->count==64) {
                complete_reply=1;
                break;
            }
        }
    }
    if (o->calling && end_call(o,chat,id,0)) return;
    if (o->answer && (putchar('\n')==EOF || fflush(stdout))) return;
    if (o->count) finish="\"tool_calls\"";
    const char *label=o->chat ? "chat" : "completion";
    if (s && s->cuda) label=o->chat ? "chat (CUDA)" : "completion (CUDA)";
    if (qwen && o->answer && bench_stats) {
        // Lookup proposals already go through bench_verify. DFlash2 and
        // MTP record their own draft blocks in the live generation.
        bench_stats->proposed+=g->proposals;
        bench_stats->accepted+=g->hits;
        bench_stats->mtp=g->mtp;
        bench_stats->dflash=g->draft!=NULL;
    }
    if (qwen) q_report(g,label);
    else if (!gemma && !o->answer) report_rate(label,start,generated);
    GenerationTiming timing;
    int cached=qwen ? g->cached : qwen3 ? q3_cached() : gpt ? gpt_cached() :
               gemma ? gc->cached : ink ? ink_cached() : s ? s->cached : 0;
    generation_timing(&timing,prompt,cached,
                      generated,gemma ? gc->verified : qwen3 ? q3_verified() : 0,start,
                      qwen ? g->first : first,qwen ? g->last : last);
    if (o->answer && !qwen && !gemma) report_chat_rates(label,&timing,cached,start,generated);
    if (gemma && !quiet)
        fprintf(stderr,"Gemma 4 prompt: %d new, %d cached in %.3f s; decode: %d tokens in %.3f s (%.2f tok/s)\n",
                timing.prompt_n,gc->cached,timing.prompt_ms/1000,timing.predicted_n,
                timing.predicted_ms/1000,timing.predicted_per_second);
    if (deferred && send_text(o->fd,headers)) return;
    if (finish_reply(o,prompt,generated,reasoning,finish,req->usage,&timing)) return;
    if (qwen && o->chat) q_retain_reply(g);
    if (gemma && g4_chat_complete(gc)) g4_learn_finish();
    if (complete_reply && !invalid_call) {
        if (qwen3) q3_learn_finish();
        if (gpt) gpt_learn_finish();
        if (qwen) cf_lookup_finish(&g->lookup);
    }
}

static int chat_prefix(const QChat *chat,int client) {
    if (client>=0 && chat->user_start && q_on_cuda() && !q_mtp_enabled())
        return chat->user_start;
    return chat->prefix;
}

void local_reply(int client, Story *s, char *json, int chat, const Sampling *defaults,int model,char **answer) {
    Request req;
    req.model=model;
    req.sampling=*defaults;
    if (parse_local(json,chat,&req)) {
        fail(client,400,model==LOCAL_GEMMA4 ? "Expected model gemma4:31b, chat messages and valid sampling options" :
            s && chat ? "Expected stories260K, one user message and valid sampling options" :
            "Check the loaded model, prompt or messages, and sampling options");
        return;
    }
    double start=seconds();
    QGeneration g;
    QChat c={0};
    G4Chat gc={.sampling=req.sampling};
    int prompt;
    if (model==LOCAL_GEMMA4) prompt=g4_begin_chat(&gc,req.prompt,req.limit);
    else if (model==LOCAL_QWEN3) prompt=q3_begin(&c,req.prompt,req.limit,&req.sampling);
    else if (model==LOCAL_GPT) {
        prompt=gpt_begin(req.prompt,chat,req.limit,&req.sampling);
        if (prompt>0 && worker_memory) gpt_learn_begin(worker_memory);
    }
    else if (s) {
        s->sampling=req.sampling;
        s->limit=req.limit;
        s->stream=req.stream;
        prompt=stories_begin(s,req.prompt);
    } else {
        QTokens t;
        const char *error=NULL;
        if (q_tokens(&t,q_context)) error="Cannot allocate tokenizer";
        else if (chat) error=q_chat(&c,&t,req.prompt);
        else if (q_text(&t,req.prompt)) error="Invalid prompt or context exceeded";
        prompt=error ? -1 : q_begin(&g,t.ids,t.count,chat_prefix(&c,client),req.limit,&req.sampling,client);
        if (prompt>0 && worker_memory && g.lookup.width) {
            // The learner replaces the prompt's exact retry proposal.
            g.long_copy=0;
            cf_lookup_begin(&g.lookup,worker_memory,t.ids,t.count);
            CfToolFormat tool={q_control(Q_CALL),q_control(Q_CALL_END),q_literal,NULL,q_code_part};
            cf_lookup_copy(&g.lookup,t.ids,t.count,&tool);
            if (chat && g.lookup.memory)
                cf_predict_text(&g.lookup.copy,t.count,&c.json,NULL,q_encode_draft,NULL,g.lookup.trace);
        }
        q_tokens_free(&t);
        if (error) {
            if (t.overflow && answer) error="Qwen4 input exceeds the configured context";
            if (t.overflow && !answer) {
                char response[384];
                snprintf(response,sizeof(response),
                    "HTTP/1.1 400 Error\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
                    "{\"error\":{\"code\":\"context_length_exceeded\",\"message\":"
                    "\"Qwen4 input exceeds the configured context of %d tokens\"}}\n",q_context);
                send_text(client,response);
            } else fail(client,400,error);
            json_free(&c.json);
            return;
        }
    }
    if (model==LOCAL_GEMMA4 && prompt<0 && prompt!=-2) {
        char error[192];
        snprintf(error,sizeof(error),prompt==-3 ?
            "Gemma 4 prompt and requested output exceed %d tokens. Reduce max_tokens or increase -c." :
            "Invalid Gemma 4 messages or tool schema, or prompt exceeds %d tokens.",gc.cap);
        fail(client,400,error);
    } else if (prompt==-2) fail(client,500,"Model evaluation failed");
    else if (prompt==-1) fail(client,400,s ? "Invalid prompt or context exceeds 512 tokens" :
                            model==LOCAL_QWEN3 ? "Invalid Qwen3 messages or context limit exceeded" :
                            model==LOCAL_GPT ? "Invalid GPT-OSS prompt or context limit exceeded" : "Empty Qwen4 prompt");
    else if (prompt>0) {
        Output o={0};
        o.answer=answer;
        o.fd=client;
        o.chat=chat;
        o.stream=req.stream;
        o.thinking=c.thinking;
        generate(&o,s,&g,&c,&gc,&req,prompt,start);
        if (model==LOCAL_GEMMA4) g4_profile_flush();
        free(o.text.data);
        free(o.reason.data);
        free(o.calls.data);
        free(o.function.data);
        if (model==LOCAL_GPT) gpt_finish();
        else if (model==LOCAL_QWEN) q_end(&g);
    }
    if (model==LOCAL_GEMMA4) g4_chat_free(&gc);
    json_free(&c.json);
}

void ink_reply(int client,char *json,int chat,int context,const Sampling *defaults,char **answer) {
    Request req={0};
    req.sampling=*defaults;
    if (parse_ink(json,chat,&req)) {
        fail(client,400,"Expected Inkling SQ15 text input and greedy sampling");
        return;
    }
    double start=seconds();
    int prompt=ink_begin(req.prompt,chat);
    if (prompt<1) {
        fail(client,prompt==-2 ? 500 : 400,prompt==-2 ? "Inkling inference failed" : "Invalid text or context exceeded");
        return;
    }
    Output o={0};
    o.answer=answer;
    o.fd=client;
    o.chat=chat;
    o.stream=req.stream;
    if (req.limit>context+1-prompt) req.limit=context+1-prompt;
    generate(&o,NULL,NULL,NULL,NULL,&req,prompt,start);
    free(o.reason.data);
    free(o.text.data);
    free(o.calls.data);
    free(o.function.data);
}

#include "models/freply.inc"

// Use the same non-thinking templates and first prediction as chat. A
// decision guide consumes the logits before sampling and no text is emitted.
static int decision_chat(LocalScorer *s,const char *body,const Sampling *sampling) {
    const char *piece;
    int n=-1;
    if (s->model==LOCAL_INK) {
        n=ink_begin(body,1);
        int marker=-1;
        if (n>0 && ink_next(&piece,&marker,sampling,1)<0) n=-2;
    } else if (s->model==LOCAL_QWEN3) {
        n=q3_begin(NULL,body,1,sampling);
        if (n>0 && q3_next(&piece)<0) n=-2;
    } else if (s->model==LOCAL_QWEN) {
        QChat chat={0};
        QTokens t={0};
        QGeneration g={0};
        if (q_tokens(&t,q_context)) return -2;
        if (!q_chat(&chat,&t,body)) {
            n=q_begin(&g,t.ids,t.count,chat_prefix(&chat,s->client),1,sampling,s->client);
            if (n>0) {
                if (q_next(&g,&piece)<0) n=-2;
                q_end(&g);
            } else if (n==-3) n=-2;
        }
        q_tokens_free(&t);
        json_free(&chat.json);
    }
    return n;
}

int local_decision(void *context,const char *prompt,int choices,float *logits) {
    LocalScorer *s=context;
    if (s->model==LOCAL_GEMMA4) return g4_decision(prompt,choices,logits);
    Sampling sampling={.guide=guide_decision(choices,logits,s->model==LOCAL_INK ? 30 : 0),.top_p=1};
    if (!sampling.guide) return -2;
    int n=-2;
    if (s->metal) n=s->metal(prompt,sampling.guide);
    else if (s->model==LOCAL_STORY) {
        Story *story=s->worker;
        story->sampling=sampling;
        story->limit=1;
        story->stream=0;
        n=stories_begin(story,prompt);
        story->sampling.guide=NULL;
    } else if (s->model==LOCAL_FLASH) {
        FlashSession *q=s->worker;
        n=ft_prompt(q->engine->tokens,prompt,0,q->prompt,q->state.cap);
        if (n>0 && fs_begin(q,n,&sampling,s->client)) n=-2;
        q->sampling.guide=NULL;
    } else if (s->model==LOCAL_GPT) {
        n=gpt_begin(prompt,0,1,&sampling);
        gpt_finish();
    } else {
        char *body=NULL;
        size_t bytes;
        FILE *f=open_memstream(&body,&bytes);
        if (f) {
            fputs("{\"messages\":[{\"role\":\"user\",\"content\":",f);
            json_quote(f,prompt);
            fputs("}],\"reasoning_effort\":\"none\"}",f);
            int bad=ferror(f);
            if (!fclose(f) && !bad) n=decision_chat(s,body,&sampling);
        }
        free(body);
    }
    if (guide_missing_label(sampling.guide)) n=-3;
    else if (n>0 && !guide_done(sampling.guide)) n=-2;
    guide_free(sampling.guide);
    return n;
}


typedef struct {
    Output out;
    char tail[129];
    int pending;
} DiffOutput;

static int diff_emit(void *arg,const char *piece) {
    DiffOutput *o=arg;
    return flash_emit(&o->out,piece,o->tail,&o->pending,0);
}

void diff_reply(int client,Diffusion *d,char *body,int chat,char **answer) {
    DiffOutput response={0};
    Output *o=&response.out;
    o->answer=answer;
    o->fd=client;
    o->chat=chat;
    DiffOptions opt=d->options;
    Json j={0};
    if (!json_parse(&j,body) || !json_is(&j,1,'{')) goto invalid;
    char *model=json_string(&j,json_get(&j,1,"model"));
    int ok=model && !strcmp(model,"diffusion");
    free(model);
    if (!ok) { fail(client,404,"This model is served as diffusion"); goto done; }
    size_t stream=json_get(&j,1,"stream");
    if (stream && !json_is(&j,stream,'t') && !json_is(&j,stream,'f')) goto invalid;
    o->stream=json_is(&j,stream,'t');
    int usage=json_is(&j,json_get(&j,json_get(&j,1,"stream_options"),"include_usage"),'t');
    if (json_get(&j,1,"tools") || json_get(&j,1,"response_format") || json_get(&j,1,"stop") ||
        json_get(&j,1,"top_p") || json_get(&j,1,"top_k")) goto invalid;
    double v;
    int requested=flash_number(&j,"n",&v);
    if (requested<0 || (requested && v!=1)) goto invalid;
    requested=flash_number(&j,"steps",&v);
    if (requested<0 || (requested && !(v>=1 && v<=DIFF_CONTEXT && v==(int)v))) goto invalid;
    if (requested) opt.steps=v;
    requested=flash_number(&j,"threshold",&v);
    if (requested<0 || (requested && !(v>=0 && v<=1))) goto invalid;
    if (requested) opt.threshold=v;
    const char *limit=json_get(&j,1,"max_tokens") ? "max_tokens" : "max_completion_tokens";
    if (json_get(&j,1,"max_tokens") && json_get(&j,1,"max_completion_tokens")) goto invalid;
    int has=flash_number(&j,limit,&v);
    if (has<0 || (has && !(v>=1 && v<=d->context && v==(int)v))) goto invalid;
    if (has) opt.length=v;
    has=flash_number(&j,"temperature",&v);
    if (has<0 || (has && !(v>=0 && v<=2))) goto invalid;
    if (has) opt.temperature=v;
    has=flash_number(&j,"seed",&v);
    if (has<0 || (has && !(v>=0 && v<=2147483647 && v==(int)v))) goto invalid;
    if (has) opt.seed=v;
    int prefix=0,suffix=0;
    if (chat) {
        size_t messages=json_get(&j,1,"messages");
        if (!json_is(&j,messages,'[') || !json_first(&j,messages)) goto invalid;
        for (size_t i=json_first(&j,messages);i;i=json_next(&j,messages,i)) {
            char *role=json_string(&j,json_get(&j,i,"role"));
            char *text=json_string(&j,json_get(&j,i,"content"));
            ok=role && text && (!strcmp(role,"user") || (!d->tiny &&
                (!strcmp(role,"assistant") || !strcmp(role,"system"))));
            if (ok) prefix=diff_turn(d,role,text,prefix);
            free(role); free(text);
            if (!ok || prefix<0 || (d->tiny && json_next(&j,messages,i))) goto invalid;
        }
        prefix=diff_turn(d,"assistant",NULL,prefix);
    } else {
        char *text=json_string(&j,json_get(&j,1,"prompt"));
        if (!text) goto invalid;
        prefix=diff_encode(d,text,d->ids,d->context);
        free(text);
        if (json_get(&j,1,"suffix")) {
            if (d->blocked || prefix<0 || prefix+opt.length>d->context) goto invalid;
            char *s=json_string(&j,json_get(&j,1,"suffix"));
            if (!s) goto invalid;
            suffix=diff_encode(d,s,d->ids+prefix+opt.length,d->context-prefix-opt.length);
            free(s);
        }
    }
    if (prefix<0 || suffix<0 || prefix+suffix+opt.length>d->context) goto invalid;
    struct timespec now;
    clock_gettime(CLOCK_REALTIME,&now);
    snprintf(o->header,sizeof(o->header),"{\"id\":\"cmpl-%ld-%ld\",\"object\":\"%s\",\"created\":%ld,\"model\":\"diffusion\",",
             now.tv_sec,now.tv_nsec,chat ? (o->stream ? "chat.completion.chunk" : "chat.completion") : "text_completion",now.tv_sec);
    const char *headers=o->stream ?
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n" :
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
    if (o->stream && send_text(client,headers)) goto done;
    double start=seconds();
    d->client=client;
    int bad=diff_generate(d,opt,prefix,suffix,diff_emit,&response);
    d->client=-1;
    if (bad || flash_emit(o,"",response.tail,&response.pending,1)) {
        if (d->history) d->history->valid=d->history->used;
        if (!o->stream) fail(client,500,"Diffusion inference failed");
        goto done;
    }
    int cached=0;
    if (d->history) {
        DiffHistory *h=d->history;
        cached=h->used;
        memcpy(h->ids+cached,d->ids+cached,(h->valid-cached)*sizeof(int));
    }
    if (answer) {
        if (putchar('\n')==EOF || fflush(stdout)) goto done;
    } else if (!o->stream && send_text(client,headers)) goto done;
    GenerationTiming timing;
    generation_timing(&timing,prefix+suffix,cached,d->generated,0,start,d->first ? d->first : seconds(),seconds());
    if (answer) report_chat_rates("chat",&timing,cached,start,d->generated);
    finish_reply(o,prefix+suffix,d->generated,0,d->generated==opt.length ? "\"length\"" : "\"stop\"",usage,&timing);
    goto done;
invalid:
    fail(client,400,"Invalid diffusion request, unsupported option or context exceeded");
done:
    free(o->text.data);
    json_free(&j);
}
