#include <stdio.h>
#include <string.h>
#include "../src/local.h"
extern int qwen4_chat(char *, int);
extern int cf_effort(int, int);
extern int cf_route(int, int);
static int check(const char *source, const char *want) {
    char buf[1024];
    strcpy(buf,source);
    int n = qwen4_chat(buf, strlen(buf));
    if (!want) return n >= 0;
    if (n != strlen(want) || strcmp(buf,want)) { printf("got %s (%d)\n",buf,n); return 1; }
    return 0;
}
static int prompt(const char *text,const char *expected) {
    char body[256];
    snprintf(body,sizeof(body),"{\"model\":\"qwen4\",\"prompt\":\"%s\",\"max_tokens\":1}",text);
    Request req={0};
    req.model=LOCAL_QWEN;
    if (parse_local(body,0,&req)) return expected!=NULL;
    return !expected || strcmp(req.prompt,expected) || req.limit!=1;
}
int main(void) {
    char history[]="{\"model\":\"gpt-oss:20b\",\"messages\":[{\"role\":\"system\",\"content\":\"JSON\"},"
                   "{\"role\":\"user\",\"content\":\"test\"}],\"reasoning_effort\":\"none\",\"max_completion_tokens\":42}";
    Request gpt={.model=LOCAL_GPT};
    if (parse_local(history,1,&gpt) || gpt.prompt!=history || gpt.limit!=42 ||
        !parse_local(history,0,&gpt)) return 12;
    memcpy(strstr(history,"none"),"high",4);
    if (!parse_local(history,1,&gpt)) return 13;
    char q3body[]="{\"model\":\"qwen3-8b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true}";
    Request q3={.model=LOCAL_QWEN3};
    if (parse_local(q3body,1,&q3) || q3.prompt!=q3body || !q3.stream ||
        !parse_local(q3body,0,&q3)) return 14;
    char tools[]="{\"model\":\"gemma4:31b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                 "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}],"
                 "\"tool_choice\":\"required\",\"stream\":true,\"max_completion_tokens\":20}";
    Request gemma={.model=LOCAL_GEMMA4};
    if (parse_local(tools,1,&gemma) || gemma.prompt!=tools || !gemma.stream ||
        gemma.limit!=20 || !strstr(gemma.prompt,"\"ping\"")) return 10;
    char sampled[]="{\"model\":\"gemma4\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
        "\"temperature\":0.7,\"top_p\":0.95,\"seed\":45,\"chat_template_kwargs\":{\"enable_thinking\":true}}";
    if (parse_local(sampled,1,&gemma) || gemma.sampling.temperature!=0.7 ||
        gemma.sampling.top_p!=0.95 || gemma.sampling.seed!=45) return 11;
    if (prompt("está","está") || prompt("est\\u00e1","está") ||
        prompt("\\ud83d\\ude80\\n\\t\\b\\f","🚀\n\t\b\f") ||
        prompt("\\ud800",NULL) || prompt("\\udfff",NULL) ||
        prompt("a\\u0000b",NULL) || prompt("\\u00zz",NULL) ||
        prompt("line\nbreak",NULL)) return 9;
    int expected[] = {3,1,2,3,4, 1,1,-1,-1,-1, 3,-1,2,3,4};
    for (int i=0; i<15; i++)
        if (cf_effort(i/5-1,i%5) != expected[i]) return 1;
    if (cf_route(3,2) != 1 || cf_route(0,0) != -1) return 2;
    if (check("{\"reasoning_effort\":\"none\",\"x\":1}", "{\"chat_template_kwargs\":{\"enable_thinking\":false},\"x\":1}")) return 3;
    if (check("{\"chat_template_kwargs\":{},\"reasoning_effort\":\"none\"}", "{\"chat_template_kwargs\":{\"enable_thinking\":false}}")) return 4;
    if (check("{\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{\"x\":1}}", "{\"chat_template_kwargs\":{\"enable_thinking\":false,\"x\":1}}")) return 5;
    if (check("{\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{\"enable_thinking\":true}}",NULL)) return 6;
    if (check("{\"reasoning_effort\":\"medium\"}",NULL)) return 7;
    const char *nested = "{\"messages\":[{\"reasoning_effort\":\"none\",\"content\":\"} \\\"\"}]}";
    if (check(nested,nested)) return 8;
    printf("Qwen4 effort and routing checks passed\n");
    return 0;
}
