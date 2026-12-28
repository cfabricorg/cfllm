// Bundle CFabric's native code object without invoking a system linker.
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    FILE *f=fopen(argv[1],"rb");
    if (!f) return 1;
    char tag[8];
    if (fseek(f,448,SEEK_SET) || fread(tag,1,8,f)!=8 || memcmp(tag,"CFQLUT01",8) ||
        fseek(f,0,SEEK_SET)) {
        fprintf(stderr,"Rebuild CFabric with gfx1030 indexed projection support\n");
        return 1;
    }
    puts("static const unsigned char hip_object[]={");
    int n=0,c;
    while ((c=fgetc(f))!=EOF) {
        printf("%d,",c);
        if (!(++n%32)) putchar('\n');
    }
    puts("};");
    return !n || ferror(f) || fclose(f) || ferror(stdout);
}
