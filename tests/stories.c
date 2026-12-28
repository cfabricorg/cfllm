#include "../src/models/stories.h"
#include <string.h>
#include <stdio.h>

static Story s;

int main(void) {
    if (stories_load("build/models/stories260K.bin","build/models/tok512.bin")) return 1;
    if (stories_begin(&s,"") != 1) return 2;
    int ids[] = {403,407,261,378,432,383,286,261,376,298,315,421,395,317,426,338};
    char text[1024] = {0};
    for (int i=0; i<16; i++) {
        char piece[8];
        if (stories_next(&s,piece) != ids[i]) return 3;
        strcat(text,piece);
    }
    printf("%s\n",text);
    if (stories_begin(&s,"Once upon a time") != 5) return 4;
    for (int i=4; i<16; i++) {
        char piece[8];
        if (stories_next(&s,piece) != ids[i]) return 5;
    }
    return 0;
}
