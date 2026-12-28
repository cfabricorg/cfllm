// Launch the local engine for [inkling], inkling:sq15 or a .strata file.
// A plain [strata] profile remains a forwarding gateway.
#include "../config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void resource(char *buf,const char *name) {
    long n=readlink("/proc/self/exe",buf,4096-32);
    if (n<0) strcpy(buf,name);
    else {
        buf[n]=0;
        strcpy(strrchr(buf,'/')+1,name);
    }
}

int inkling_launch(const char *path,int device,const char *prompt,int tokens,int context,int port,int draft,int inspect) {
    if (device!=DEVICE_CUDA && device!=DEVICE_HIP) {
        fprintf(stderr,"Inkling SQ15 needs --cuda or --hip and a local Strata installation\n");
        return 1;
    }
    char script[4096],count[16],size[16],listen[16];
    resource(script,"tools/inkling.py");
    char *args[20]={"python3",script,"--backend",device==DEVICE_HIP ? "hip" : "cuda"};
    int a=4;
    if (context) {
        snprintf(size,sizeof(size),"%d",context);
        args[a++]="--context";
        args[a++]=size;
    }
    if (inspect) args[a++]="--check";
    else if (prompt) {
        snprintf(count,sizeof(count),"%d",tokens ? tokens : 64);
        args[a++]="--tokens";
        args[a++]=count;
        // The value may itself start with an option such as --fetch.
        char *value=malloc(strlen(prompt)+10);
        if (!value) return 1;
        strcpy(value,"--prompt=");
        strcat(value,prompt);
        args[a++]=value;
    } else if (port) {
        snprintf(listen,sizeof(listen),"%d",port);
        args[a++]="--gateway-port";
        args[a++]=listen;
    }
    if (draft==1) {
        args[a++]="--draft";
        args[a++]="dflash2";
    }
    if (path) {
        args[a++]="--";
        args[a++]=(char *)path;
    }
    args[a]=NULL;
    execvp(args[0],args);
    perror("Cannot launch tools/inkling.py");
    return 1;
}
