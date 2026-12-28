// Bundle only CFabric's own PTX in the executable. No runtime source lookup.
#include <stdio.h>
#include <string.h>

int main(int argc,char **argv) {
    for (int i=1; i<argc; i++) {
        const char *path=argv[i];
        const char *name=strrchr(path,'/');
        name=name ? name+1 : path;
        const char *dot=strchr(name,'.');
        if (!dot) return 1;
        FILE *f=fopen(path,"rb");
        if (!f) return 1;
        printf("static const char ptx_%.*s[] = \"",(int)(dot-name),name);
        int c;
        while ((c=fgetc(f))!=EOF) {
            if (c=='\n') printf("\\n\"\n\"");
            else {
                if (c=='"' || c=='\\') putchar('\\');
                putchar(c);
            }
        }
        if (ferror(f)) return 1;
        fclose(f);
        puts("\";");
    }
    return ferror(stdout)!=0;
}
