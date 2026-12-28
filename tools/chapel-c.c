// Expose CFabric's Chapel lowering for its source-only Mach-O linker.
#include "internal.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    void (*parse)(Parser *) = dlsym(lib, "ch_parse");
    void (*lower)(Parser *) = dlsym(lib, "ch_lower");
    if (!parse || !lower) {
        fprintf(stderr, "%s lacks the CFabric Chapel frontend\n", argv[1]);
        return 1;
    }
    FILE *f = fopen(argv[2], "rb");
    if (!f || fseek(f, 0, SEEK_END)) return 1;
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET)) return 1;
    char *source = calloc(size + 1, 1);
    if (!source || fread(source, 1, size, f) != size) return 1;
    fclose(f);
    Parser p = {.cursor = source, .line_start = source, .line = 1};
#ifdef CFLLM_CHAPEL_OPTIONS
    ChapelOptions options = {0};
    p.options = &options;
#endif
    parse(&p);
    lower(&p);
    return puts(p.code) < 0 || fflush(stdout) != 0;
}
