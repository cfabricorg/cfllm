#ifndef CFLLM_TRAIN_READER_H
#define CFLLM_TRAIN_READER_H
#include <stdio.h>

// Return 1 for a nonempty record, 0 at EOF and -1 for a broken record.
static int training_line(FILE *f,char *line,size_t cap,long *number) {
    size_t len=0;
    for (;;) {
        int ch=fgetc(f);
        if (ch==EOF || ch=='\n') {
            if (ch==EOF && !len) return ferror(f) ? -1 : 0;
            (*number)++;
            if (!len) continue;
            line[len]=0;
            return ferror(f) ? -1 : 1;
        }
        if (!ch || len+1==cap) { (*number)++; return -1; }
        line[len++]=ch;
    }
}
#endif
