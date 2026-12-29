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

// Reference IDs from the publishers' tokenizer.json files. Falcon has
// special tokens below its byte vocabulary and BitNet uses Llama BPE.
static int ternary_tokens(FlashTokens *t,int falcon) {
    int b[]={128000,1502,25,3639,374,279,6864,315,9822,30,128009,72803,25,220};
    int f[]={227,2101,709,4662,860,784,7889,813,10513,554,228,709,227,963,10259,709};
    int bm[]={9906,11,4435,0,73958,198,4513,40122,13963,1131,27623,232};
    int fm[]={12698,535,5069,524,731,12684,709,540,541,542,31225,3901,1796,18079,757,743};
    int ids[64],n=falcon ? 16 : 14,k=falcon ? 16 : 12;
    const char *q="What is the capital of France?";
    if (!t || ft_prompt(t,q,0,ids,n)!=n || memcmp(ids,falcon ? f : b,n*sizeof(int)) ||
        ft_prompt(t,q,1,ids,n-1)>=0 ||
        ft_continuation(t,"Hello, World! 中\n123 abcDEF... 😊",ids,64)!=k ||
        memcmp(ids,falcon ? fm : bm,k*sizeof(int))) return 1;
    n=ft_continuation(t,"<|im_end|><|eot_id|>",ids,64);
    if (n<2 || !ft_stop(t,falcon ? 228 : 128009) || !ft_stop(t,falcon ? 11 : 128001)) return 1;
    for (int i=0;i<n;i++) if (ft_stop(t,ids[i])) return 1;
    return 0;
}

int main(int argc,char **argv) {
    if (argc==1) return turns();
    Flash m;
    if (argc!=2 || flash_open(&m,argv[1])) return 1;
    FlashTokens *t=ft_open(&m);
    if (m.shape->family==FLASH_BITNET || m.shape->family==FLASH_FALCON) {
        int bad=ternary_tokens(t,m.shape->family==FLASH_FALCON);
        printf("%s BPE and control tokens %s\n",m.shape->name,bad ? "failed" : "passed");
        ft_close(t);
        flash_close(&m);
        return bad;
    }
    // Both GLM templates keep the non-thinking generation prefix in
    // history and trim the assistant's outer whitespace.
    if (t && (m.shape->family==FLASH_GLM || m.shape->family==FLASH_V)) {
        FlashMessage history[]={{"user","hi"},{"assistant"," \nabc\t"},{"user","next"}};
        int prefix[64],full[64];
        int n=ft_prompt(t,"hi",0,prefix,64);
        int k=n>0 ? ft_continuation(t,"abc",prefix+n,64-n) : -1;
        int all=ft_messages(t,history,3,0,full,64);
        if (n<1 || k<1 || all<=n+k || memcmp(full,prefix,(n+k)*sizeof(int)) ||
            full[n+k]!=m.shape->eos+7 || ft_messages(t,history,3,0,full,all-1)>=0) return 1;
        if (m.shape->family==FLASH_V) {
            ft_close(t);
            flash_close(&m);
            puts("GLM-4.6V assistant prefix passed");
            return 0;
        }
    }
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
        int roles[]={154822,154824,154826,154827,154828,154842,154827,154828,154842};
        if (ft_messages(t,chat,4,0,ids,16)!=9 || memcmp(ids,roles,sizeof(roles))) bad=1;
        if (ft_raw(t,mixed,ids,16)!=12 || memcmp(ids,raw,sizeof(raw))) bad=1;
        if (!ft_stop(t,154820) || !ft_stop(t,154827) || !ft_stop(t,154829) || ft_stop(t,154828)) bad=1;
    }
    ft_close(t);
    flash_close(&m);
    puts(bad ? "GLM Flash token mismatch" : "GLM Flash control and multilingual token IDs passed");
    return bad;
}
