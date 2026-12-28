#include <stdio.h>
#include <string.h>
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
int main(void) {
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
