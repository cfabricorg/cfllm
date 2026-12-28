#include "../src/models/qtoken.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc!=2 || qtoken_load(argv[1],142742,142708)) return 1;
    int ids[512];
    int expected[]={142709,8614,198,24059,286,4853,369,716,310,974,13,142710,198,
        142709,846,198,9348,11,1806,0,220,17,18,142710,198,142709,73219,198,142732,142733};
    if (q_encode("Hello, world! 23",1,ids)!=30 || memcmp(ids,expected,sizeof(expected))) return 1;
    const char *text="Kubernetes 1. ¡Hola! 👋";
    int n=q_encode(text,0,ids);
    char decoded[1024]={0};
    for (int i=0; i<n; i++) strcat(decoded,q_piece(ids[i]));
    if (strcmp(decoded,text)) return 1;
    puts("Qwen4 chat template and UTF-8 round trip passed");
    return 0;
}
