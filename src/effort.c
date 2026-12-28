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
