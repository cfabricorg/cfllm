// Reference IDs from llama_tokenize on the pinned GLM-4.7 Q4_K_M
// with special-token recognition disabled for the user content.
#include "../src/models/ftoken.h"
#include <string.h>

static int turns(void) {
    const char *separator="<sep>";
    for (int split=0;split<=5;split++) {
        FlashTurn turn={0};
        char first[16]="4",second[16];
        memcpy(first+1,separator,split);
        strcpy(second,separator+split);
        strcat(second," human:");
        if (strcmp(ft_reka_turn(&turn,first),"4") || turn.stop!=(split==5)) return 1;
        if (!turn.stop && *ft_reka_turn(&turn,second)) return 1;
        if (!turn.stop || *turn.held) return 1;
    }
    FlashTurn turn={0};
    if (*ft_reka_turn(&turn,"<") ||
        strcmp(ft_reka_turn(&turn,"reasoning>1 <se"),"<reasoning>1 ") ||
        strcmp(ft_reka_turn(&turn,"t <sep"),"<set ") ||
        strcmp(turn.held,"<sep") || turn.stop) return 1;
    if (*ft_reka_turn(&turn,"> human:") || !turn.stop) return 1;
    puts("Reka Flash split turn separators passed");
    return 0;
}

int main(int argc,char **argv) {
    if (argc==1) return turns();
    Flash m;
    if (argc!=2 || flash_open(&m,argv[1])) return 1;
    FlashTokens *t=ft_open(&m);
    int expected[]={154822,154824,154827,2507,504,220,16,311,220,20,1667,75994,13,154828,154842};
    int raw[]={102169,197,21873,2303,151581,81959,76478,91,29,220,108714,100461};
    const char *question="Count from 1 to 5 using commas.";
    const char *mixed="中文\t Hello  \n🌍 <|assistant|> 12345";
    int ids[16];
    int bad=!t;
    if (t) {
        for (int think=0;think<=1;think++) {
            expected[14]=154842-think;
            if (ft_prompt(t,question,think,ids,15)!=15 || memcmp(ids,expected,sizeof(expected)) ||
                ft_prompt(t,question,think,ids,14)>=0) bad=1;
        }
        // Isolate control IDs from BPE merges, including the reasoning
        // delimiters on a preceding assistant turn.
        FlashMessage chat[]={{"system",""},{"user",""},{"assistant",""},{"user",""}};
        int roles[]={154822,154824,154826,154827,154828,154841,154842,154827,154828,154842};
        if (ft_messages(t,chat,4,0,ids,16)!=10 || memcmp(ids,roles,sizeof(roles))) bad=1;
        if (ft_raw(t,mixed,ids,16)!=12 || memcmp(ids,raw,sizeof(raw))) bad=1;
        if (!ft_stop(t,154820) || !ft_stop(t,154827) || !ft_stop(t,154829) || ft_stop(t,154828)) bad=1;
    }
    ft_close(t);
    flash_close(&m);
    puts(bad ? "GLM Flash token mismatch" : "GLM Flash control and multilingual token IDs passed");
    return bad;
}
