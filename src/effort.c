#include "models/inkling.h"
// Scan only object member boundaries. Keep prompts, tool payloads and numeric
// literals byte-for-byte, and let the provider validate the complete schema.
#include <string.h>
extern int cf_effort(int, int);

typedef struct {
    char *key, *start, *end;
} Field;

static char *space(char *s) {
    while (*s == ' ' || *s == '\r' || *s == '\n' || *s == '\t') s++;
    return s;
}

static char *string_end(char *p) {
    if (*p != '"') return NULL;
    p++;
    while (*p) {
        if (*p == '"') return p+1;
        if (*p == '\\') {
            p++;
            if (!*p) return NULL;
        }
        p++;
    }
    return NULL;
}

static char *value_end(char *p) {
    if (*p == '"') return string_end(p);
    if (*p != '{' && *p != '[') {
        char *q = p;
        while (*q && !strchr(" \r\n\t,}]", *q)) q++;
        if (q == p) return NULL;
        return q;
    }
    int depth = 1;
    p++;
    while (*p) {
        if (*p == '"') {
            p = string_end(p);
            if (!p) return NULL;
        } else {
            if (*p == '[' || *p == '{') depth++;
            if (*p == ']' || *p == '}') depth--;
            p++;
            if (!depth) return p;
        }
    }
    return NULL;
}

static int match(char *a, char *end, const char *literal) {
    return end-a == strlen(literal) && !memcmp(a,literal,end-a);
}

// Return 1 for a match, 0 for absent, -1 for malformed or duplicate.
static int find_field(char *obj, const char *name, Field *out) {
    char *p = space(obj);
    if (*p != '{') return -1;
    p = space(p+1);
    int found = 0;
    while (*p != '}') {
        char *key = p;
        p = string_end(p);
        if (!p) return -1;
        int wanted = match(key,p,name);
        p = space(p);
        if (*p != ':') return -1;
        char *start = space(p+1);
        p = value_end(start);
        if (!p) return -1;
        if (wanted) {
            if (found) return -1;
            out->key = key;
            out->start = start;
            out->end = p;
            found = 1;
        }
        p = space(p);
        if (*p == '}') break;
        if (*p != ',') return -1;
        p = space(p+1);
    }
    return found;
}

// Caller supplies a terminated body with 64 bytes of extra room.
int qwen4_chat(char *body, int length) {
    Field effort, kwargs, enabled;
    int has = find_field(body, "\"reasoning_effort\"", &effort);
    if (has < 0) return -1;
    if (!has) return length;
    int level = 0;
    if (match(effort.start,effort.end,"\"none\"") || match(effort.start,effort.end,"\"off\"")) level = 1;
    else if (match(effort.start,effort.end,"\"low\"")) level = 2;
    else if (match(effort.start,effort.end,"\"high\"")) level = 3;
    else if (match(effort.start,effort.end,"\"xhigh\"")) level = 4;
    else return -1;
    int thinking = -1;
    int kw = find_field(body, "\"chat_template_kwargs\"", &kwargs);
    if (kw < 0) return -1;
    if (kw) {
        int flag = find_field(kwargs.start, "\"enable_thinking\"", &enabled);
        if (flag < 0) return -1;
        if (flag) {
            if (match(enabled.start,enabled.end,"true")) thinking = 1;
            else if (match(enabled.start,enabled.end,"false")) thinking = 0;
            else return -1;
        }
    }
    if (cf_effort(thinking,level) < 0) return -1;
    if (level != 1) return length;
    // The Qwen4 chat schema rejects "off" and its encoder rejects "none".
    // Replace the field with template kwargs, or merge into the existing map.
    char *tail = effort.end;
    char *dst = effort.key;
    if (!kw) {
        const char *replacement = "\"chat_template_kwargs\":{\"enable_thinking\":false}";
        int size = strlen(replacement);
        memmove(dst+size,tail,body+length-tail+1);
        memcpy(dst,replacement,size);
        return length + size - (tail-dst);
    }
    char *after = space(tail);
    if (*after == ',') tail = after+1;
    else {
        while (dst > body && strchr(" \r\n\t",dst[-1])) dst--;
        if (dst == body || dst[-1] != ',') return -1;
        dst--;
    }
    int removed = tail-dst;
    char *insert = kwargs.start+1;
    if (insert > tail) insert -= removed;
    memmove(dst,tail,body+length-tail+1);
    length -= removed;
    if (thinking == 0) return length;
    const char *field = *space(insert) == '}' ? "\"enable_thinking\":false" : "\"enable_thinking\":false,";
    int size = strlen(field);
    memmove(insert+size,insert,body+length-insert+1);
    memcpy(insert,field,size);
    return length+size;
}

#include "local.h"
#include "models/qwen4.h"
#include "json.h"
#include <stdlib.h>

const char *local_name(int model) {
    if (model==LOCAL_DIFFUSION) return "diffusion";
    if (model==LOCAL_FLASH) return "flash";
    if (model==LOCAL_QWEN3) return "qwen3-8b";
    if (model==LOCAL_QWEN) return "qwen4";
    if (model==LOCAL_GPT) return "gpt-oss:20b";
    if (model==LOCAL_GEMMA4) return "gemma4:31b";
    if (model==LOCAL_INK) return INK_NAME;
    return "stories260K";
}

// Chat models render their templates from the structured body.
int parse_local(char *json, int chat, Request *req) {
    Field f;
    char *end = value_end(space(json));
    if (!end || *space(end)) return -1;
    if (find_field(json,"\"model\"",&f)!=1 || *f.start!='"' ||
        (!match(f.start+1,f.end-1,local_name(req->model)) &&
         !(req->model==LOCAL_GEMMA4 && match(f.start+1,f.end-1,"gemma4")))) return -1;
    int has = find_field(json,"\"stream\"",&f);
    if (has < 0) return -1;
    req->stream = has && match(f.start,f.end,"true");
    if (has && !req->stream && !match(f.start,f.end,"false")) return -1;
    req->limit = req->model==LOCAL_STORY || req->model==LOCAL_GEMMA4 ? 64 : chat ? 512 : 16;
    has = find_field(json,"\"max_tokens\"",&f);
    int direct=req->model==LOCAL_GPT || req->model==LOCAL_GEMMA4 || req->model==LOCAL_QWEN3;
    if (direct || req->model==LOCAL_INK || req->model==LOCAL_QWEN) {
        int newer=find_field(json,"\"max_completion_tokens\"",&f);
        if (newer<0 || (has && newer)) return -1;
        if (newer) has=1;
    }
    if (has < 0) return -1;
    if (has) {
        int n = 0;
        for (char *p = f.start; p < f.end; p++) {
            if (*p < '0' || *p > '9') return -1;
            n = n*10 + *p-'0';
            if (n > (req->model ? Q_MAX_CONTEXT : 512)) return -1;
        }
        if (!n) return -1;
        req->limit = n;
    }
    const char *keys[]={"\"temperature\"","\"top_p\"","\"top_k\"","\"seed\""};
    for (int i=0; i<4; i++) {
        has=find_field(json,keys[i],&f);
        if (has<0) return -1;
        if (!has) continue;
        char *tail;
        double x=strtod(f.start,&tail);
        if (*f.start<'0' || *f.start>'9' || tail!=f.end ||
            set_sampling(&req->sampling,i,x)) return -1;
    }
    if (find_field(json,"\"stop\"",&f)) return -1;
    req->usage=0;
    has=find_field(json,"\"stream_options\"",&f);
    if (has<0) return -1;
    if (has && find_field(f.start,"\"include_usage\"",&f)==1)
        req->usage=match(f.start,f.end,"true");
    if ((req->model==LOCAL_QWEN || req->model==LOCAL_INK) && chat) {
        if (find_field(json,"\"messages\"",&f)!=1 || *f.start!='[' ||
            find_field(json,"\"tools\"",&f)<0 || find_field(json,"\"tool_choice\"",&f)<0 ||
            find_field(json,"\"reasoning_effort\"",&f)<0) return -1;
        req->prompt=json;
        return 0;
    }
    if (req->model!=LOCAL_GEMMA4 && req->model!=LOCAL_QWEN3 && find_field(json,"\"tools\"",&f)) return -1;
    has=find_field(json,"\"reasoning_effort\"",&f);
    if (has<0 || (has && (!direct ||
        (!match(f.start,f.end,"\"none\"") && !match(f.start,f.end,"\"off\""))))) return -1;
    if (direct) {
        has=find_field(json,"\"max_reasoning_tokens\"",&f);
        if (has<0 || (has && !match(f.start,f.end,"0"))) return -1;
        if (!chat || find_field(json,"\"messages\"",&f)!=1 || *f.start!='[') return -1;
        if (req->model==LOCAL_GEMMA4 && (req->sampling.guide ||
            find_field(json,"\"response_format\"",&f))) return -1;
        req->prompt=json;
        return 0;
    }
    if (chat) {
        if (find_field(json,"\"messages\"",&f) != 1 || *f.start != '[') return -1;
        char *user = space(f.start+1);
        end = value_end(user);
        if (!end || *space(end) != ']') return -1;
        if (find_field(user,"\"role\"",&f) != 1 || !match(f.start,f.end,"\"user\"")) return -1;
        if (find_field(user,"\"content\"",&f) != 1) return -1;
    } else if (find_field(json,"\"prompt\"",&f) != 1) return -1;
    if (*f.start != '"') return -1;
    req->prompt = f.start+1;
    // Keep plain UTF-8 in the request buffer. For escaped prompts reuse
    // the chat decoder, including surrogate pairs and embedded NUL checks.
    for (char *p=req->prompt; p<f.end-1; p++) {
        if ((unsigned char)*p<32) return -1;
        if (*p!='\\') continue;
        char after=*f.end;
        *f.end=0;
        Json j;
        char *decoded=json_parse(&j,f.start) ? json_string(&j,1) : NULL;
        *f.end=after;
        json_free(&j);
        if (!decoded) return -1;
        strcpy(req->prompt,decoded);
        free(decoded);
        return 0;
    }
    f.end[-1]=0;
    return 0;
}

int parse_ink(char *json,int chat,Request *req) {
    req->model=LOCAL_INK;
    return parse_local(json,chat,req) || req->sampling.temperature!=0;
}
