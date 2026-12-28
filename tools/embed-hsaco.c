// Bundle CFabric's native code object without invoking a system linker.
#include <stdio.h>
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    FILE *f=fopen(argv[1],"rb");
    if (!f) return 1;
    puts("static const unsigned char hip_object[]={");
    int n=0,c;
    while ((c=fgetc(f))!=EOF) {
        printf("%d,",c);
        if (!(++n%32)) putchar('\n');
    }
    puts("};");
    return !n || ferror(f) || fclose(f) || ferror(stdout);
}
