#ifndef CFLLM_ROUTER_H
#define CFLLM_ROUTER_H
#include "providers.h"
#include "timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// A socket pair lets the optional catalog reuse the native System One chat
// scorer without a second HTTP listener. Prompts stay off the command line.
static int router_score(int argc,char **argv) {
    Config config={.count=1,.strategy=ROUTE_PRIORITY};
    Provider *p=config.providers;
    if (argc!=8 || strlen(argv[3])>=sizeof(p->url) || strlen(argv[4])>=sizeof(p->model) ||
        strlen(argv[5])>=sizeof(p->key_env)) return 1;
    strcpy(p->name,"target");
    strcpy(p->url,argv[3]);
    strcpy(p->model,argv[4]);
    strcpy(p->key_env,argv[5]);
    p->systemone=CHAT_DECISIONS;
    p->timeout=atoi(argv[6]);
    int n=atoi(argv[7]);
    if (n<1 || n>65536 || p->timeout<1 || providers_init()) return 1;
    char *body=malloc(n+1);
    if (!body || fread(body,1,n,stdin)!=n) { free(body); return 1; }
    body[n]=0;
    quiet=1;
    providers_request(1,&config,body,n,1);
    free(body);
    return 0;
}

static int python_tool(const char *tool,int argc,char **argv) {
    char script[4096],binary[4096];
    long n=readlink("/proc/self/exe",binary,sizeof(binary)-1);
    if (n<0) {
        if (strlen(argv[0])>=sizeof(binary)) return 1;
        strcpy(binary,argv[0]);
    } else binary[n]=0;
    char *slash=strrchr(binary,'/');
    int prefix=slash ? slash-binary+1 : 0;
    if (prefix+strlen(tool)>=sizeof(script)) return 1;
    memcpy(script,binary,prefix);
    strcpy(script+prefix,tool);
    char **args=calloc(argc+3,sizeof(char *));
    if (!args) return 1;
    args[0]="python3";
    args[1]=script;
    args[2]=binary;
    for (int i=1;i<argc;i++) args[i+2]=argv[i];
    execvp(args[0],args);
    perror(tool);
    free(args);
    return 1;
}

static int router_command(int argc,char **argv) {
    if (argc>2 && !strcmp(argv[2],"--score-chat")) return router_score(argc,argv);
    return python_tool("tools/router/main.py",argc,argv);
}
#endif
