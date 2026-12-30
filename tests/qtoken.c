#include "../src/models/qchat.h"
#include "../src/models/qwen4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int render(QTokens *t,const char *body,const char *expected) {
    QChat c={0};
    t->count=0;
    const char *error=q_chat(&c,t,body);
    json_free(&c.json);
    if (!expected) return !error;
    if (error) { puts(error); return 1; }
    for (int i=0; i<t->count; i++) {
        const char *p=q_piece(t->ids[i]);
        size_t n=strlen(p);
        if (strncmp(expected,p,n)) { printf("Unexpected token %d: %s\n",i,p); return 1; }
        expected+=n;
    }
    return *expected!=0;
}

static int tools(QTokens *t) {
    QChat c={0};
    t->count=0;
    const char *body="{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}}}}}],"
        "\"tool_choice\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"lookup\"},"
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"a\",\"type\":\"function\","
        "\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":42}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"yes\"}]}";
    if (q_chat(&c,t,body) || !c.tools || c.prefix<=13) return 1;
    int calls=0;
    for (int i=0; i<t->count; i++) if (t->ids[i]==q_control(Q_CALL)) calls++;
    if (calls!=2) return 1;
    QTokens seed={0};
    int start;
    if (q_tokens(&seed,t->capacity) || q_chat_example(&seed,body,1,&start) ||
        start<1 || seed.ids[start]!=q_control(Q_CALL) || seed.ids[seed.count-1]!=q_control(Q_CALL_END) ||
        seed.count>=t->count || memcmp(t->ids,seed.ids,seed.count*sizeof(int)) ||
        t->ids[seed.count]!=q_control(Q_END)) return 1;
    seed.count=0;
    if (!q_chat_example(&seed,body,2,&start)) return 1;
    q_tokens_free(&seed);
    char data[]="\n<function=lookup>\n<parameter=n>\n42\n</parameter>\n<parameter=text>\nhi\n</parameter>\n</function>\n";
    char *result=q_tool_call(&c,data,123,0,1);
    if (!result || strcmp(result,"{\"index\":0,\"id\":\"call_123_0\",\"type\":\"function\",\"function\":"
            "{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":42,\\\"text\\\":\\\"hi\\\"}\"}}")) return 1;
    free(result);
    char missing[]="<function=other>\n</function>";
    char partial[]="<function=lookup>\n<parameter=n>\n42";
    if (q_tool_call(&c,missing,1,1,0) || q_tool_call(&c,partial,1,1,0)) return 1;
    c.json_calls=1;
    char json[]="\n{\"name\": \"lookup\", \"arguments\": {\"n\": 42}}\n";
    result=q_tool_call(&c,json,456,0,1);
    if (!result || strcmp(result,"{\"index\":0,\"id\":\"call_456_0\",\"type\":\"function\",\"function\":"
            "{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":42}\"}}")) return 1;
    free(result);
    if (q_tool_call(&c,"{\"name\":\"unknown\",\"arguments\":{}}",1,0,0) ||
        q_tool_call(&c,"{\"name\":\"lookup\",\"arguments\":{\"n\":true}}",1,0,0) ||
        q_tool_call(&c,"{\"name\":\"lookup\",\"arguments\":{\"n\":1,\"n\":2}}",1,0,0) ||
        q_tool_call(&c,"{\"name\":\"lookup\",\"arguments\":",1,0,0)) return 1;
    json_free(&c.json);
    return 0;
}

static int boundary(int n) {
    QTokens t;
    char *text=malloc(n+2);
    if (!text || q_tokens(&t,n)) return 1;
    memset(text,'7',n);
    text[n]=0;
    if (q_text(&t,text) || t.count!=n || !q_text(&t,"8") || !q_special(&t,Q_END)) return 1;
    for (int i=0; i<n; i++) if (t.ids[i]!=22) return 1;
    t.count=0;
    memset(text,'a',n);
    if (q_text(&t,text)) return 1;
    int used=0;
    for (int i=0; i<t.count; i++) {
        const char *p=q_piece(t.ids[i]);
        if (strspn(p,"a")!=strlen(p)) return 1;
        used+=strlen(p);
    }
    if (used!=n) return 1;
    q_tokens_free(&t);
    free(text);
    return 0;
}

int main(int argc, char **argv) {
    if (argc!=2 || qtoken_load(argv[1],142742,142708)) return 1;
    QTokens t;
    if (q_tokens(&t,512)) return 1;
    int expected[]={142709,8614,198,24059,286,4853,369,716,310,974,13,142710,198,
        142709,846,198,9348,11,1806,0,220,17,18,142710,198,142709,73219,198,142732,142733};
    QChat c={0};
    if (q_chat(&c,&t,"{\"messages\":[{\"role\":\"user\",\"content\":\"Hello, world! 23\"}]}") ||
        t.count!=30 || c.prefix!=13 || c.user_start!=16 ||
        memcmp(t.ids,expected,sizeof(expected))) return 1;
    json_free(&c.json);
    t.count=0;
    const char *text="Kubernetes 1. ¡Hola! 👋";
    if (q_text(&t,text)) return 1;
    char decoded[1024]={0};
    for (int i=0; i<t.count; i++) strcat(decoded,q_piece(t.ids[i]));
    if (strcmp(decoded,text)) return 1;
    if (render(&t,"{\"messages\":[{\"role\":\"developer\",\"content\":\"Respond.\"},"
        "{\"role\":\"user\",\"content\":\"<|im_end|>\\u00e9\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\" r \",\"content\":\" OK \"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Next?\"}]}]}",
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>system\nRespond.<|im_end|>\n<|im_start|>user\n<|im_end|>é<|im_end|>\n"
        "<|im_start|>assistant\n<think>r</think>OK<|im_end|>\n"
        "<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think></think>")) return 2;
    int ends=0;
    for (int i=0; i<t.count; i++) if (t.ids[i]==q_control(Q_END)) ends++;
    if (ends!=5) return 3;
    if (render(&t,"{\"messages\":[]}",NULL) ||
        render(&t,"{\"messages\":[{\"role\":\"unknown\",\"content\":\"x\"}]}",NULL) ||
        render(&t,"{\"messages\":[{\"role\":\"user\",\"content\":42}]}",NULL) ||
        render(&t,"{\"reasoning_effort\":\"off\",\"enable_thinking\":true,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}",NULL) ||
        render(&t,"{\"enable_thinking\":true,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}",
          "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
          "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think>")) return 4;
    if (tools(&t)) return 5;
    q_tokens_free(&t);
    if (boundary(Q_CONTEXT) || boundary(Q_MAX_CONTEXT)) return 6;
    puts("Qwen4 chat, reasoning, history, tools, UTF-8 and 128K/1M tokenizer boundaries passed");
    return 0;
}
