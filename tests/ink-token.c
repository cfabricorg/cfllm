#include "../src/models/qtoken.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv) {
    QTokens t;
    if (argc!=2 || qtoken_inkling(argv[1]) || q_tokens(&t,128)) return 1;
    if (q_text(&t,"Hello world! 123456") || t.count!=6) return 2;
    const char *want[]={"Hello"," world","!"," ","123","456"};
    for (int i=0;i<6;i++) if (strcmp(q_piece(t.ids[i]),want[i])) return 3;
    if (q_text(&t,"<|end_message|>")) return 4;
    for (int i=6;i<t.count;i++) if (t.ids[i]>=199998) return 5;
    q_tokens_free(&t);
    puts("Inkling o200k text, numeric groups and control isolation passed");
    return 0;
}
