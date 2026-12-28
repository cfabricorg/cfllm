// Reference IDs from llama_tokenize on the pinned GLM-4.7 Q4_K_M
// with special-token recognition disabled for the user content.
#include "../src/models/ftoken.h"
#include <string.h>

int main(int argc,char **argv) {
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
        if (ft_raw(t,mixed,ids,16)!=12 || memcmp(ids,raw,sizeof(raw))) bad=1;
        if (!ft_stop(t,154820) || !ft_stop(t,154827) || !ft_stop(t,154829) || ft_stop(t,154828)) bad=1;
    }
    ft_close(t);
    flash_close(&m);
    puts(bad ? "GLM Flash token mismatch" : "GLM Flash control and multilingual token IDs passed");
    return bad;
}
