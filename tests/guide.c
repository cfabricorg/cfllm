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

// Qwen3 and GPT-OSS use role-tagged instructions. TinyStories folds the
// same transcript into one short user turn. Qwen4 guides named calls too.
#define TOOLS "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]"
#define NAMED ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"weather\"}}}"
static int tool_loop(int stories,int qwen) {
    char *body=strdup(CHAT TOOLS NAMED);
    Guide *g=NULL;
    CHECK(!guide_prepare(&g,&body,stories,qwen) && g);
    CHECK(strstr(body,"weather") && strstr(body,"test"));
    const char *args="{\"weather\":{\"city\":\"Paris\"}}";
    CHECK(!guide_feed(g,"{\"wrong\":{}",11));
    CHECK(!guide_feed(g,"{\"weather\":{}}",14));
    CHECK(guide_feed(g,args,strlen(args)));
    int call=0;
    char *value=guide_result(g,1,&call);
    CHECK(call && value && strstr(value,"\"index\":0") && strstr(value,"\"id\":\"call_"));
    CHECK(strstr(value,"\"name\":\"weather\"") && strstr(value,"\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\""));
    free(value);
    guide_free(g);
    free(body);
    if (qwen) {
        body=strdup(CHAT TOOLS "}");
        CHECK(!guide_prepare(&g,&body,0,qwen) && !g && !strcmp(body,CHAT TOOLS "}"));
        free(body);
        return 0;
    }
    body=strdup("{\"messages\":[{\"role\":\"user\",\"content\":\"test\"},"
                "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\","
                "\"type\":\"function\",\"function\":{\"name\":\"weather\",\"arguments\":\"{}\"}}]},"
                "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"17 degrees\"}]," TOOLS "}");
    CHECK(!guide_prepare(&g,&body,stories,qwen) && guide_auto_tools(g));
    CHECK(strstr(body,"17 degrees") && strstr(body,"c1"));
    const char *final="{\"$answer\":\"17 C\"}";
    CHECK(guide_feed(g,final,strlen(final)));
    value=guide_result(g,0,&call);
    CHECK(!call && value && !strcmp(value,"17 C"));
    free(value);
    free(body);
    guide_free(g);
    body=strdup(CHAT TOOLS ",\"tool_choice\":\"none\"}");
    CHECK(!guide_prepare(&g,&body,stories,qwen) && !g && !strstr(body,"weather"));
    free(body);
    return 0;
}

int main(void) {
    {
        unsigned char mask[]={0,1,1,0};
        float scores[]={99,3,2,100};
        unsigned rng=123;
        Sampling sampling={0};
        output_allowed=mask;
        CHECK(sample_row(&sampling,&rng,scores,4,NULL,NULL)==1);
        sampling.temperature=1;
        sampling.top_p=1;
        for (int k=0;k<=4;k++) for (int i=0;i<32;i++) {
            sampling.top_k=k;
            int id=sample_row(&sampling,&rng,scores,4,NULL,NULL);
            CHECK(id==1 || id==2);
        }
        output_allowed=NULL;
    }
    CHECK(!tool_loop(0,0) && !tool_loop(1,0) && !tool_loop(0,GUIDE_QWEN4) && !tool_loop(0,GUIDE_QWEN3));
    {
        const char *cases[]={CHAT TOOLS "}",CHAT TOOLS ",\"tool_choice\":\"required\"}",
            "{\"messages\":[{\"role\":\"tool\",\"content\":\"1\"}]}",
            "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{}]}]}"};
        Guide *g=NULL;
        for (int i=0;i<4;i++) {
            char *request=strdup(cases[i]);
            const char *error=guide_prepare(&g,&request,0,GUIDE_QWEN4_NO_TOOLS);
            CHECK(error && strstr(error,"disabled") && !g);
            free(request);
        }
        char *request=strdup(CHAT "\"tools\":[]}");
        CHECK(!guide_prepare(&g,&request,0,GUIDE_QWEN4_NO_TOOLS) && !g);
        free(request);
    }
    Guide *args=guide_parameters("{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"]}");
    CHECK(args && !guide_accepts(args,"{}") && !guide_accepts(args,"{\"n\":true}"));
    CHECK(guide_accepts(args,"{\"n\":2}") && !guide_accepts(args,"{\"n\":1,\"n\":2}"));
    CHECK(!guide_accepts(args,"{\"n\":1") && guide_accepts(args,"{\"n\":-1}"));
    guide_free(args);
    args=guide_parameters("{\"type\":\"object\",\"properties\":{\"reads\":{\"type\":\"array\","
        "\"items\":{\"type\":\"object\"},\"minItems\":1,\"maxItems\":2},\"empty\":{\"type\":\"array\",\"maxItems\":0}}}");
    CHECK(args && guide_accepts(args,"{\"reads\":[{}],\"empty\":[]}"));
    CHECK(guide_accepts(args,"{\"reads\":[{},{}]}") && !guide_accepts(args,"{\"empty\":[0]}"));
    CHECK(!guide_accepts(args,"{\"reads\":[]}") && !guide_accepts(args,"{\"reads\":[{},{},{}]}"));
    guide_free(args);
    CHECK(!guide_parameters("{\"properties\":{\"q\":{\"type\":\"array\",\"minItems\":2,\"maxItems\":1}}}"));
    CHECK(!guide_parameters("{\"properties\":{\"q\":{\"type\":\"array\",\"maxItems\":-1}}}"));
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
    // Collect complete letter logits even when greedy top-k would hide all
    // candidates. A duplicate token adds mass, and IDs need not be ordered.
    const char *labels[]={"AA","B"," A","A","Z"};
    float raw[]={900,100,99.5,99.5,500},logits[2];
    s.guide=guide_decision(2,logits,0);
    s.top_k=1;
    CHECK(s.guide && sample_row(&s,&rng,raw,5,candidate,labels)==2);
    CHECK(guide_done(s.guide) && !guide_missing_label(s.guide));
    CHECK(logits[1]==100 && logits[0]>100.19 && logits[0]<100.20);
    guide_free(s.guide);
    s.guide=guide_decision(2,logits,0);
    CHECK(sample_row(&s,&rng,raw,2,candidate,labels)==-1 && guide_missing_label(s.guide));
    guide_free(s.guide);
    s.guide=guide_decision(2,logits,30);
    CHECK(sample_row(&s,&rng,raw,3,candidate,labels)==1);
    CHECK(logits[1]<30 && logits[1]>29 && logits[0]<logits[1]);
    guide_free(s.guide);
    CHECK(!guide_decision(1,logits,0) && !guide_decision(27,logits,0));
    puts("Guided decoding: token boundaries, nested types, enums, masks and invalid prefixes passed");
    return 0;
}
