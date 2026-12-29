#include "prediction.h"
#include <stdlib.h>
#include <string.h>

// The request remains valid if a hint is absent, malformed, too long
// or unsupported. Only a successful bounded encoding can become a draft.
static char *candidate(const Json *j) {
    size_t p=json_get(j,1,"prediction");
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
        if (!raw || !strstr(raw,"prediction") || !json_parse(&local,raw)) return;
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
