// Private pipe to block_train.py. Keep the 40 frozen layers resident.
// A frame holds a reset bit and a count, followed by that many int32
// tokens. The final token anchors the noisy block. At continuation the
// caller resends that anchor as the first token of the new clean span.
#include "../models/dflash.h"
#include "../config.h"
#include <stdio.h>
#include <string.h>

int overtone_features(int argc,char **argv) {
    if (argc!=5 || (strcmp(argv[3],"4") && strcmp(argv[3],"8")) ||
        (strcmp(argv[4],"plain") && strcmp(argv[4],"tiled"))) return 1;
    int width=argv[3][0]-'0';
    Config cfg;
    if (read_config("etc/qwen4.toml",&cfg) || !cfg.snapshot || q_load(cfg.weights) || q_cuda()) return 1;
    q_expert_mass=cfg.expert_mass;
    q_threads(cfg.threads);
    if ((!strcmp(argv[4],"tiled") && q_prepare_tiles()) ||
        q_overtone_load("build/models/overtone",width)) return 1;
    QState *state=NULL;
    int ids[16384],frame[2],pos=0;
    float hidden[Q_TILE*2048];
    int failed=1;
    for (;;) {
        size_t bytes=fread(frame,1,sizeof(frame),stdin);
        if (!bytes && feof(stdin)) { failed=0; break; }
        if (bytes!=sizeof(frame) || (frame[0]!=0 && frame[0]!=1)) break;
        if (frame[0]) {
            q_free(state);
            state=q_new();
            pos=0;
        }
        int count=frame[1];
        if (!state || count<1 || count>16384 || pos+count-1+width>q_context ||
            fread(ids,sizeof(int),count,stdin)!=count) break;
        for (int j=0;j<count;j++) if (ids[j]<0 || ids[j]>=q_vocab()) goto done;
        for (int j=0;j<count-1;j+=Q_TILE) {
            int rows=count-1-j;
            if (q_tile(state,ids+j,rows<Q_TILE ? rows : Q_TILE,0,NULL,NULL)<0) goto done;
        }
        pos+=count-1;
        size_t n=(width-1)*2048;
        if (q_overtone_hidden(state,ids[count-1],hidden) ||
            fwrite(hidden,sizeof(float),n,stdout)!=n || fflush(stdout)) break;
    }
done:
    q_free(state);
    return failed;
}
