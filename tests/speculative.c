#include "../src/speculative.h"
#include <stdio.h>
int main(void) {
    int cost[9]={0};
    if (cf_draft_delay(cost,1,1,20000) || cost[1]!=20000) return 5;
    // 30 ms buys one prediction after a miss but two on a hit.
    if (cf_draft_delay(cost,2,1,30000)!=8 || cf_draft_delay(cost,2,1,30000)!=16) return 5;
    if (cf_draft_delay(cost,4,4,60000) || cf_draft_delay(cost,4,3,60000)) return 5;
    if (!cf_draft_delay(cost,2,2,30000) || cf_draft_delay(cost,2,2,30000)) return 5;
    if (cf_draft_delay(cost,1,1,2147483647) || cost[1]!=22500) return 5;
    if (cf_draft_delay(cost,8,1,2147483647)!=16 || cf_draft_delay(cost,9,1,1)) return 5;
    int target[9], draft[8], cases = 0;
    GreedyStep s;
    // Both stop markers terminate a tile even when guesses match.
    int ids[]={2,4,6,8};
    for (int i=0; i<4; i++) {
        if (cf_verified_rows(ids,ids,4,ids[i],-1)!=i+1 ||
            cf_verified_rows(ids,ids,4,-1,ids[i])!=i+1) return 1;
    }
    if (!greedy_step(draft,8,target,8,9,7,&s)) return 1;
    if (!greedy_step(draft,1,target,2,0,7,&s)) return 2;
    for (int n=0; n<=8; n++) {
        for (int mismatch=0; mismatch<=n; mismatch++) {
            for (int stop=0; stop<=n+1; stop++) {
                for (int remaining=1; remaining<=n+2; remaining++) {
                    for (int i=0; i<=n; i++) {
                        target[i] = i == stop ? 99 : i+10;
                        if (i<n) draft[i] = i == mismatch ? 77 : target[i];
                    }
                    if (greedy_step(draft,n,target,n+1,remaining,99,&s)) return 3;
                    int emit = mismatch+1;
                    if (emit > stop+1) emit = stop+1;
                    if (emit > remaining) emit = remaining;
                    int accepted = emit < mismatch ? emit : mismatch;
                    if (s.accepted != accepted || s.discard != n-accepted ||
                        s.emit != emit || s.finished != (emit == remaining || emit == stop+1)) {
                        printf("verify failed n=%d mismatch=%d eos=%d budget=%d\n",n,mismatch,stop,remaining);
                        return 4;
                    }
                    cases++;
                }
            }
        }
    }
    printf("Greedy verification passed %d cases\n",cases);
    return 0;
}
