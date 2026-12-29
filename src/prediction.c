#include "prediction.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int word(char c) {
    return (c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='_';
}

// A short literal in a change request can be quoted, or a single name
// or number. Keep the guess conservative when the instruction is prose.
static int atom(const char **at,char *out) {
    const char *p=*at;
    char quote=*p=='`' || *p=='"' || *p=='\'' ? *p++ : 0;
    int n=0;
    while (*p && *p!='\n' && *p!='\r' && *p!=quote) {
        char c=*p;
        if (!quote && !word(c) && !strchr("-./",c)) break;
        if (n>=128 || c=='\\') return 0;
        out[n++]=*p++;
    }
    if (!n || (quote && *p!=quote)) return 0;
    if (quote) p++;
    else if (out[n-1]=='.') n--;
    if (!n) return 0;
    out[n]=0;
    *at=p;
    return 1;
}

// Propose one literal replacement in a source block supplied by the
// current user. This scratch string never becomes part of the chat.
static char *replacement(char *message) {
    const char *p=message;
    if (!strncasecmp(p,"please ",7)) p+=7;
    int replace=!strncasecmp(p,"replace ",8);
    if (!replace && strncasecmp(p,"change ",7) && strncasecmp(p,"rename ",7)) return NULL;
    p+=replace ? 8 : 7;
    char old[129],next[129];
    if (!atom(&p,old) || strncasecmp(p,replace ? " with " : " to ",replace ? 6 : 4)) return NULL;
    p+=replace ? 6 : 4;
    if (!atom(&p,next) || !strcmp(old,next) || (*p && !strchr(" \r\n\t,.;",*p))) return NULL;
    char *source=strstr(p,"\n\n");
    if (!source || source-p>512) return NULL;
    source+=2;
    if (!strncmp(source,"```",3)) {
        char *start=strchr(source,'\n');
        char *end=start ? strstr(start+1,"\n```") : NULL;
        if (!end || end[4+strspn(end+4," \r\n\t")]) return NULL;
        *end=0;
        source=start+1;
    }
    if (!strchr(source,'\n')) return NULL;
    char *hit=strstr(source,old);
    if (!hit || strstr(hit+1,old)) return NULL;
    size_t length=strlen(old);
    if ((hit>source && word(hit[-1]) && word(old[0])) ||
        (word(hit[length]) && word(old[length-1]))) return NULL;
    size_t before=hit-source,after=strlen(hit+length),count=strlen(next);
    char *out=malloc(before+count+after+1);
    if (!out) return NULL;
    memcpy(out,source,before);
    memcpy(out+before,next,count);
    memcpy(out+before+count,hit+length,after+1);
    return out;
}

static char *user_edit(const Json *j) {
    size_t messages=json_get(j,1,"messages"),last=0;
    for (size_t i=json_first(j,messages);i;i=json_next(j,messages,i)) last=i;
    size_t body=json_get(j,last,"content");
    if (!json_is(j,body,'"') || j->tokens[body].end-j->tokens[body].start>8192) return NULL;
    char *role=json_string(j,json_get(j,last,"role"));
    char *text=role && !strcmp(role,"user") ? json_string(j,body) : NULL;
    free(role);
    char *result=text ? replacement(text) : NULL;
    free(text);
    return result;
}

// The request remains valid if a hint is absent, malformed, too long
// or unsupported. Only a successful bounded encoding can become a draft.
static char *candidate(const Json *j) {
    size_t p=json_get(j,1,"prediction");
    if (!p) return user_edit(j);
    if (!json_is(j,p,'{')) return NULL;
    size_t body=json_get(j,p,"content");
    if (!json_is(j,body,'"') || j->tokens[body].end-j->tokens[body].start>8192) return NULL;
    char *type=json_string(j,json_get(j,p,"type"));
    char *text=type && !strcmp(type,"content") ? json_string(j,body) : NULL;
    free(type);
    return text;
}

void cf_predict_text(CfCopyDraft *d,int prompt,const Json *parsed,const char *raw,
                     CfEncodeDraft encode,const void *tok,int trace) {
    if (d->count || prompt<=0) return;
    Json local={0};
    if (!parsed || !parsed->tokens) {
        if (!raw || (!strstr(raw,"prediction") && !strstr(raw,"\\n\\n")) ||
            !json_parse(&local,raw)) return;
        parsed=&local;
    }
    char *text=candidate(parsed);
    json_free(&local);
    int n=text && *text ? encode(tok,text,d->ids,CF_COPY_TOKENS) : 0;
    free(text);
    if (n<3 || n>CF_COPY_TOKENS) return;
    d->start=prompt;
    d->count=n;
    if (trace) fprintf(stderr,"Verifying %d predicted text tokens\n",n);
}
