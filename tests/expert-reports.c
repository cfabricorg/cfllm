// Feed positions in layer-major order like a tiled prefill. Repeated
// tokens take different routes. No checkpoint or GPU is needed.
#include "../src/expert_reports.h"
#include "../src/experts.h"
#include "../src/output.h"
#include <stdlib.h>

int cli_json=1;
ExpertPolicy expert_policy;
const char *word_group(int group) { return group ? "latin" : "special"; }
void print_word(const Word *w) { printf("\"%s\"",w->text); }

int main(void) {
    Word words[]={{"X","X","control",0,1},{"A","A",NULL,1,1},{"B","B",NULL,1,0}};
    Vocabulary vocab={.words=words,.size=3};
    int widths[256]={0,5,0,4};
    ExpertLog log={.vocab=&vocab,.width=widths,.k=2,.prompt=2,.generate=2};
    const int tokens[]={0,1,1,2};
    const int ids[][2]={{0,1},{0,2},{2,0},{1,2},{0,1},{0,1},{0,1},{1,2}};
    const float weights[]={3,2};
    for (int i=0;i<8;i++) expert_record(&log,i%4,i<4 ? 1 : 3,tokens[i%4],ids[i],weights,2);
    ExpertFilter all={-1,-1,0,1,BY_HITS},focus={1,2,1,2,BY_LIFT};
    if (expert_window(&log) || expert_timeline(&log,&all) || expert_timeline(&log,&focus)) return 1;
    expert_policy.drop[1][4]=1;
    if (expert_usage(&log,&all) || expert_usage(&log,&focus)) return 1;
    if (expert_pairs(&log,&all) || expert_pairs(&log,&focus)) return 1;
    log.phase=PHASE_DECODE;
    if (expert_window(&log) || expert_timeline(&log,&all)) return 1;
    int duplicate[]={2,2};
    expert_record(&log,4,1,0,duplicate,weights,2);
    free(log.routes);
    return !log.bad;
}
