#include "../src/guide.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr,"guide failed at line %d\n",__LINE__); return 1; } } while (0)
#define CHAT "{\"messages\":[{\"role\":\"user\",\"content\":\"test\"}],"
#define FORMAT CHAT "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":"
#define END "}}}"
static const char *test_schema=FORMAT
    "{\"type\":\"object\",\"properties\":{"
    "\"name\":{\"enum\":[\"abc\",\"abd\"]},"
    "\"list\":{\"type\":\"array\",\"items\":{\"type\":[\"integer\",\"null\"]}},"
    "\"obj\":{\"type\":\"object\",\"additionalProperties\":false},"
    "\"flag\":{\"type\":\"boolean\"}},\"required\":[\"name\",\"list\"]}" END;

static int accept(const char *request,const char *prefix,int complete) {
    char *body=strdup(request);
    Guide *g=NULL;
    const char *error=guide_prepare(&g,&body,0,0);
    int ok=!error && g;
    for (size_t i=0;ok && prefix[i];i++) ok=guide_feed(g,prefix+i,1);
    if (ok && complete) {
        int call=0;
        char *answer=guide_result(g,0,&call);
        ok=answer && !call && !strcmp(answer,prefix);
        free(answer);
    }
    guide_free(g);
    free(body);
    return ok;
}

static const char *candidate(void *ctx,int row,size_t *length) {
    const char **words=ctx;
    *length=strlen(words[row]);
    return words[row];
}

int main(void) {
    Guide *args=guide_parameters("{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"]}");
    CHECK(args && !guide_accepts(args,"{}") && !guide_accepts(args,"{\"n\":true}"));
    CHECK(guide_accepts(args,"{\"n\":2}") && !guide_accepts(args,"{\"n\":1,\"n\":2}"));
    CHECK(!guide_accepts(args,"{\"n\":1") && guide_accepts(args,"{\"n\":-1}"));
    guide_free(args);
    args=guide_parameters(NULL);
    CHECK(guide_accepts(args,"{}") && !guide_accepts(args,"{\"x\":3}"));
    guide_free(args);
    CHECK(!guide_parameters("{\"type\":\"string\"}"));
    CHECK(accept(test_schema,"{\"name\":\"abd\",\"list\":[-42,null,0],\"obj\":{},\"flag\":false}",1));
    CHECK(accept(test_schema,"{\"list\":[],\"name\":\"abc\"}",1));
    CHECK(!accept(test_schema,"{\"name\":\"abz",0));
    CHECK(!accept(test_schema,"{\"name\":\"abc\"}",0));
    CHECK(!accept(test_schema,"{\"list\":[1.",0));
    CHECK(!accept(test_schema,"{\"list\":[1,]",0));
    CHECK(!accept(test_schema,"{\"obj\":{\"bad",0));
    CHECK(!accept(test_schema,"{\"list\":[],\"list",0));
    CHECK(!accept(FORMAT "{\"type\":\"object\",\"oneOf\":[]}" END,"",0));
    const char *plain=CHAT "\"response_format\":{\"type\":\"json_object\"}}";
    CHECK(accept(plain,"{\"a\":[[true,1.3e-4],{\"b\":\"😄\\n\"}]}",1));
    CHECK(!accept(plain,"{\"key\":01",0));
    CHECK(!accept(plain,"{}{}",0));
    CHECK(accept(plain,"{\"escape\":\"\\ud83d\\ude00\"}",1));
    CHECK(!accept(plain,"{\"escape\":\"\\ud83d\"",0));
    CHECK(!accept(plain,"{\"escape\":\"\\udc00",0));
    const char *numbers=FORMAT "{\"type\":\"object\",\"properties\":{\"n\":{\"enum\":[1,10]}}}" END;
    CHECK(accept(numbers,"{\"n\":10}",1));
    CHECK(accept(numbers,"{\"n\":1}",1));
    CHECK(!accept(numbers,"{\"n\":11}",0));
    char *body=strdup(test_schema);
    Sampling s={0};
    CHECK(!guide_prepare(&s.guide,&body,0,0) && s.guide);
    const char *words[]={"{\"invalid\":","{\"name\":\"abc\",","{\"list\":[]}"};
    float scores[]={12,1,9};
    unsigned rng=42;
    CHECK(sample_row(&s,&rng,scores,3,candidate,words)==1);
    CHECK(!guide_feed(s.guide,"}",1));
    const char *tail="\"list\":[]}";
    CHECK(guide_feed(s.guide,tail,strlen(tail)) && guide_done(s.guide));
    guide_free(s.guide);
    free(body);
    puts("Guided decoding: token boundaries, nested types, enums, masks and invalid prefixes passed");
    return 0;
}
