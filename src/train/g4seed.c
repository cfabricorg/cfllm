// Re-tokenize reviewed JSONL with the local Gemma checkpoint. Only
// assistant turns supply labels, even in a multi-turn tool example.
#include "g4learn.h"
#include "chat.h"
#include "reader.h"
#include "../models/g4chat.h"
#include <stdlib.h>

int g4_learn_import(G4Learn *l,const G4Tokenizer *tokenizer,const char *path,int online) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    G4Replay *examples=calloc(1,sizeof(*examples));
    long number=0;
    char line[65536];
    int bad=!examples;
    while (!bad) {
        int rc=training_line(f,line,sizeof(line),&number);
        if (!rc) break;
        if (rc<0) { bad=1; break; }
        TrainChat row={0};
        bad=train_chat(&row,line);
        for (int i=0;!bad && i<row.count;i++) {
            if (row.items[i].role!=TrainAssistant) continue;
            G4Chat chat={.cap=G4_CONTEXT};
            int start;
            bad=g4_chat_example(&chat,tokenizer,line,i,&start);
            if (!bad) cf_replay_append(examples,chat.ids,start,chat.n-start);
            g4_chat_free(&chat);
        }
        train_chat_free(&row);
    }
    if (fclose(f)) bad=1;
    if (!bad) bad=g4_learn_seed(l,examples,online);
    if (bad) fprintf(stderr,"Cannot import Gemma draft examples from %s at line %ld\n",path,number);
    free(examples);
    return bad;
}
