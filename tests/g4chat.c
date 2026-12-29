#include "../src/models/g4chat.h"
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Gemma chat test failed at line %d\n",__LINE__); return 1; } } while (0)
#define WEATHER "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"description\":\"Temperature\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"unit\":{\"enum\":[\"C\",\"F\"],\"type\":\"string\"}," \
    "\"city\":{\"type\":\"string\",\"description\":\"City name\"}},\"required\":[\"city\"]}}}],"
#define ASK "\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}"
#define CALL ",{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\"," \
    "\"function\":{\"name\":\"weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}]}"
#define RESULT ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"21\"}"
#define QUOTE "<|\"|>"
// Expected template text from the GGUF's tokenizer.chat_template.
#define PREFIX "<bos><|turn>system\n<|tool>declaration:weather{description:" QUOTE "Temperature" QUOTE \
    ",parameters:{properties:{city:{description:" QUOTE "City name" QUOTE ",type:" QUOTE "STRING" QUOTE \
    "},unit:{enum:[" QUOTE "C" QUOTE "," QUOTE "F" QUOTE "],type:" QUOTE "STRING" QUOTE "}},required:[" \
    QUOTE "city" QUOTE "],type:" QUOTE "OBJECT" QUOTE "}}<tool|><turn|>\n<|turn>user\nWeather in Paris?<turn|>\n<|turn>model\n"

static int matches(const G4Tokenizer *t,const char *body,const char *expected) {
    G4Chat c={0};
    int bad=g4_chat_prompt(&c,t,body);
    int ok=bad && !expected;
    if (!bad && expected) {
        char *data=NULL;
        size_t size=0;
        FILE *f=open_memstream(&data,&size);
        if (!f) return 0;
        for (int i=0;i<c.n;i++) if (g4_write(t,c.ids[i],f)) bad=1;
        ok=!fclose(f) && !bad && data && !strcmp(data,expected);
        if (!ok) fprintf(stderr,"Unexpected template: %s\n",data);
        free(data);
    }
    g4_chat_free(&c);
    return ok;
}

static int feed(G4Chat *c,const char *s,int http,int stream,char **call) {
    int ids[256];
    int n=g4_text(c->tokenizer,s,strlen(s),ids,256);
    if (n<1) return -1;
    for (int i=0;i<n;i++) if (g4_chat_token(c,ids[i],http,stream,call)!=1 || *call) return -1;
    return 0;
}

static int output(const G4Tokenizer *t) {
    G4Chat c={0};
    char *call=NULL;
    CHECK(!g4_chat_prompt(&c,t,WEATHER ASK CALL RESULT "]}"));
    CHECK(g4_chat_token(&c,100,0,0,&call)==1 && !g4_chat_complete(&c));
    CHECK(!feed(&c,"thought\n",0,0,&call));
    CHECK(g4_chat_token(&c,G4_CALL,0,0,&call)==1 && !call);
    CHECK(g4_chat_token(&c,101,0,0,&call)==1 && !call && g4_chat_complete(&c));
    CHECK(g4_chat_token(&c,G4_CALL,0,0,&call)==1 && !call && !g4_chat_complete(&c));
    CHECK(!feed(&c,"call:weather{city:",0,0,&call));
    CHECK(g4_chat_token(&c,G4_QUOTE,0,0,&call)==1);
    CHECK(!feed(&c,"Paris, \"é\"\n<tool_call|>",0,0,&call));
    CHECK(g4_chat_token(&c,G4_QUOTE,0,0,&call)==1);
    CHECK(!feed(&c,"}",0,0,&call));
    CHECK(g4_chat_token(&c,G4_END_CALL,0,0,&call)==1 && call && g4_chat_complete(&c));
    CHECK(!strcmp(call,"{\"id\":\"call_2\",\"type\":\"function\",\"function\":{\"name\":\"weather\","
            "\"arguments\":{\"city\":\"Paris, \\\"é\\\"\\u000a<tool_call|>\"}}}"));
    free(call);
    CHECK(g4_chat_token(&c,G4_CALL,1,1,&call)==1);
    CHECK(!feed(&c,"call:weather{city:",1,1,&call));
    CHECK(g4_chat_token(&c,G4_QUOTE,1,1,&call)==1);
    CHECK(!feed(&c,"Rome",1,1,&call));
    CHECK(g4_chat_token(&c,G4_QUOTE,1,1,&call)==1);
    CHECK(!feed(&c,"}",1,1,&call));
    CHECK(g4_chat_token(&c,G4_END_CALL,1,1,&call)==1 && call);
    CHECK(strstr(call,"\"index\":1") && strstr(call,"\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\""));
    free(call);
    g4_chat_free(&c);
    const char *invalid[]={"call:weather{}","call:weather{city:42}","call:wrong{}","call:weather{city:",
        "call:weather{city:true,city:false}","call:weather{}{}","call:weather{city:\"Paris\"}"};
    for (int i=0;i<sizeof(invalid)/sizeof(*invalid);i++) {
        G4Chat bad={0};
        CHECK(!g4_chat_prompt(&bad,t,WEATHER ASK "]}"));
        CHECK(g4_chat_token(&bad,G4_CALL,0,0,&call)==1);
        CHECK(!feed(&bad,invalid[i],0,0,&call));
        CHECK(g4_chat_token(&bad,G4_END_CALL,0,0,&call)<0 && !call);
        g4_chat_free(&bad);
    }
    G4Chat forced={0};
    CHECK(!g4_chat_prompt(&forced,t,"{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}],"
        "\"tool_choice\":\"required\"," ASK "]}"));
    CHECK(!g4_chat_complete(&forced) && !feed(&forced,"}",0,0,&call));
    CHECK(g4_chat_token(&forced,G4_END_CALL,0,0,&call)==1 && call && strstr(call,"\"name\":\"ping\""));
    free(call);
    g4_chat_free(&forced);
    return 0;
}

static int nested(const G4Tokenizer *t) {
    const char *request="{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\"}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"sum\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"data\":{\"type\":\"object\",\"properties\":{\"rows\":{\"type\":\"array\","
        "\"items\":{\"type\":\"integer\"}},\"round\":{\"type\":\"boolean\"}},\"required\":[\"rows\"]}},"
        "\"required\":[\"data\"]}}}],\"parallel_tool_calls\":false,"
        "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"sum\"}}," ASK "]}";
    G4Chat c={0};
    char *call=NULL;
    CHECK(!g4_chat_prompt(&c,t,request));
    CHECK(!feed(&c,"data:{rows:[-3,4],round:false}}",0,0,&call));
    CHECK(g4_chat_token(&c,G4_END_CALL,0,0,&call)==1 && call);
    CHECK(strstr(call,"\"name\":\"sum\"") && strstr(call,"{\"data\":{\"round\":false,\"rows\":[-3,4]}}"));
    free(call);
    CHECK(g4_chat_token(&c,G4_CALL,0,0,&call)<0 && !call);
    g4_chat_free(&c);
    G4Chat disabled={0};
    CHECK(!g4_chat_prompt(&disabled,t,WEATHER "\"tool_choice\":\"none\"," ASK "]}"));
    CHECK(g4_chat_token(&disabled,G4_CALL,0,0,&call)<0 && !call);
    g4_chat_free(&disabled);
    return 0;
}

static int check(const G4Tokenizer *t) {
    CHECK(matches(t,WEATHER ASK "]}",PREFIX "<|channel>thought\n<channel|>"));
    CHECK(matches(t,WEATHER ASK CALL RESULT "]}",PREFIX "<|tool_call>call:weather{city:" QUOTE "Paris" QUOTE
        "}<tool_call|><|tool_response>response:weather{value:" QUOTE "21" QUOTE "}<tool_response|>"));
    CHECK(matches(t,"{" ASK CALL RESULT "]}","<bos><|turn>user\nWeather in Paris?<turn|>\n<|turn>model\n"
        "<|tool_call>call:weather{city:" QUOTE "Paris" QUOTE "}<tool_call|>"
        "<|tool_response>response:weather{value:" QUOTE "21" QUOTE "}<tool_response|>"));
    CHECK(matches(t,WEATHER ASK CALL ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":["
        "{\"type\":\"text\",\"text\":\"Paris\"},{\"type\":\"text\",\"text\":\"21\"}]}]}",
        PREFIX "<|tool_call>call:weather{city:" QUOTE "Paris" QUOTE "}<tool_call|>"
        "<|tool_response>response:weather{value:" QUOTE "Paris\n21" QUOTE "}<tool_response|>"));
    CHECK(matches(t,WEATHER ASK CALL ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":["
        "{\"type\":\"image_url\",\"text\":\"not a text part\"}]}]}",NULL));
    CHECK(matches(t,"{" ASK CALL "]}",NULL));
    CHECK(matches(t,WEATHER ASK CALL "]}",NULL));
    CHECK(matches(t,WEATHER ASK RESULT "]}",NULL));
    CHECK(matches(t,WEATHER ASK CALL ",{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"4\"}]}",NULL));
    CHECK(matches(t,WEATHER "\"tool_choice\":\"required\"," ASK "]}",PREFIX "<|channel>thought\n<channel|><|tool_call>call:weather{"));
    CHECK(matches(t,WEATHER "\"tool_choice\":\"none\"," ASK "]}",
        "<bos><|turn>user\nWeather in Paris?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"));
    CHECK(matches(t,WEATHER "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"unknown\"}}," ASK "]}",NULL));
    CHECK(matches(t,"{\"messages\":[],\"messages\":[]}",NULL));
    G4Chat c={0};
    CHECK(!g4_chat_prompt(&c,t,WEATHER ASK CALL ",{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
        "\"content\":\"<|tool_call><|\\\"|><tool_response|>\"}]}"));
    int calls=0,ends=0,quotes=0;
    for (int i=0;i<c.n;i++) {
        calls+=c.ids[i]==G4_CALL;
        ends+=c.ids[i]==G4_END_RESPONSE;
        quotes+=c.ids[i]==G4_QUOTE;
    }
    CHECK(calls==1 && ends==1 && quotes==20);
    g4_chat_free(&c);
    return 0;
}

static int examples(const G4Tokenizer *t) {
    const char *turns=WEATHER ASK CALL RESULT ",{\"role\":\"assistant\","
        "\"content\":\"Paris is warm <|tool_call> today.\"}]}";
    for (int label=1;label<=3;label+=2) {
        G4Chat c={0},live={0};
        int start;
        CHECK(!g4_chat_prompt(&live,t,label==1 ? WEATHER ASK "]}" : WEATHER ASK CALL RESULT "]}"));
        CHECK(!g4_chat_example(&c,t,turns,label,&start));
        CHECK(start==live.n && !memcmp(c.ids,live.ids,start*sizeof(int)));
        if (label==1) {
            CHECK(c.ids[start]==G4_CALL && c.ids[c.n-1]==G4_END_CALL);
            char *call=NULL;
            for (int j=start;j<c.n;j++) {
                CHECK(!call && g4_chat_token(&live,c.ids[j],0,0,&call)==1);
            }
            CHECK(call && strstr(call,"\"city\":\"Paris\""));
            free(call);
        } else {
            for (int j=start;j<c.n;j++) CHECK(c.ids[j]>=107);
        }
        g4_chat_free(&c);
        g4_chat_free(&live);
    }
    G4Chat bad={0};
    int start;
    CHECK(g4_chat_example(&bad,t,turns,2,&start));
    g4_chat_free(&bad);
    return 0;
}

int main(int argc,char **argv) {
    G4Model m;
    if (argc!=2 || g4_open(&m,argv[1])) return 1;
    int bad=check(m.tokenizer) || output(m.tokenizer) || nested(m.tokenizer) || examples(m.tokenizer);
    g4_close(&m);
    if (!bad) puts("Gemma 4 tool declarations, history and validated calls passed");
    return bad;
}
