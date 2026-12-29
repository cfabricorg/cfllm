// Bundle only CFabric's own PTX in the executable. No runtime source lookup.
#include <stdio.h>
#include "cf_cuda.h"
#include <string.h>

int main(int argc,char **argv) {
#ifdef CF_CUDA_MMA_SLOTS
    printf("#define CFLLM_MMA_SLOTS %d\n",CF_CUDA_MMA_SLOTS);
#endif
    for (int i=1; i<argc; i++) {
        const char *path=argv[i];
        const char *name=strrchr(path,'/');
        name=name ? name+1 : path;
        const char *dot=strchr(name,'.');
        if (!dot) return 1;
        FILE *f=fopen(path,"rb");
        if (!f) return 1;
        printf("#define CFLLM_PTX_%.*s 1\n",(int)(dot-name),name);
        printf("static const char ptx_%.*s[] = \"",(int)(dot-name),name);
        // CFabric names every entry cf_k_0. Give the embedded kernels
        // distinct names in CUDA traces without any runtime rewriting.
        char line[4096];
        const char pattern[]=".entry cf_k_0";
        int length=sizeof(pattern)-1;
        int named=0;
        while (fgets(line,sizeof(line),f)) {
            const char *entry=strstr(line,pattern);
            for (const char *q=line; *q; q++) {
                if (q==entry && (q[length]==' ' || q[length]=='(')) {
                    printf(".entry cf_%.*s",(int)(dot-name),name);
                    named++;
                    q+=length-1;
                } else if (*q=='\n') printf("\\n\"\n\"");
                else {
                    if (*q=='"' || *q=='\\') putchar('\\');
                    putchar(*q);
                }
            }
        }
        if (ferror(f) || named!=1) {
            fprintf(stderr,"Expected one cf_k_0 entry in %s\n",path);
            return 1;
        }
        fclose(f);
        puts("\";");
    }
    return ferror(stdout)!=0;
}
