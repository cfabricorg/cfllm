#include "fsession.h"
#include "qwen4.h"
#include "../timing.h"
#include <stdlib.h>
#include <string.h>

int flash_run(const char *path,const char *user,int limit,int context,int think,long budget,int device,
              const char *image,const char *projector,const Sampling *defaults,const char *adapter) {
    double start=seconds();
    FlashEngine e;
    if (limit<1 || limit>=(context ? context : 8192)) {
        fprintf(stderr,"Invalid Flash context or completion limit\n");
        return 1;
    }
    if (fs_load(&e,path,context,device,budget,1)) return 1;
    context=e.cap;
    if (limit>=context) {
        fs_unload(&e);
        fprintf(stderr,"Invalid Flash context or completion limit\n");
        return 1;
    }
    FlashSession q={0};
    int bad=1;
    float *embeddings=NULL;
    int *ids=malloc(context*sizeof(int));
    if (!ids || fs_adapter(&e,adapter)) goto done;
    int n=ft_prompt(e.tokens,user,think,ids,context-limit);
    if (n<1) {
        fprintf(stderr,"Invalid prompt or prompt plus -n exceeds context %d\n",context);
        goto done;
    }
    if (image) {
        // [gMASK] <sop> <|user|> newline, then one delimited image.
        if (n<4 || n+FV_TOKENS+2>context-limit) {
            fprintf(stderr,"Image plus text and -n exceed context %d\n",context);
            goto done;
        }
        embeddings=flash_image(&e,image,projector,budget);
        if (!embeddings) goto done;
        memmove(ids+4+FV_TOKENS+2,ids+4,(n-4)*sizeof(int));
        ids[4]=151339;
        for (int i=0;i<FV_TOKENS;i++) ids[5+i]=151363;
        ids[5+FV_TOKENS]=151340;
        n+=FV_TOKENS+2;
    }
    if (fs_allocate(&q,&e,n+limit-1,NULL) || fs_bind(&q)) goto done;
    q.state.image=embeddings;
    q.state.image_start=5;
    for (int i=0;i<n;i++) q.prompt[i]=ids[i];
    double ready=seconds();
    if (!quiet) fprintf(stderr,"%s %s %d prompt tokens, estimated %ld bytes at context %d\n",
        e.model.shape->name,e.backend,n,e.estimate,context);
    Sampling sampling={0};
    QPoolStats pool={0};
    int pool_on=getenv("CF_POOL_STATS")!=NULL;
    double pool_wall=0;
    if (pool_on) { q_pool_profile(&pool); pool_wall=seconds(); }
    if (fs_begin(&q,n,defaults ? defaults : &sampling,-1)) goto done;
    if (pool_on) {
        double w=seconds()-pool_wall;
        q_pool_profile(NULL);
        fprintf(stderr,"pool[prefill]: jobs=%d locks=%d lock=%.3fs waits=%d wait=%.3fs wall=%.3fs\n",
                pool.jobs,pool.locks,pool.lock_s,pool.waits,pool.wait_s,w);
        memset(&pool,0,sizeof(pool));
        q_pool_profile(&pool);
        pool_wall=seconds();
    }
    double first=seconds(),end=first;
    int count=0;
    FlashTurn turn={0};
    while (!ft_stop(e.tokens,q.token)) {
        end=seconds();
        const char *piece=ft_piece(e.tokens,q.token);
        if (e.model.shape->family==FLASH_REKA) piece=ft_reka_turn(&turn,piece);
        if (fputs(piece,stdout)<0 || fflush(stdout)) goto done;
        if (++count>=limit || turn.stop) break;
        if (fs_next(&q,limit-count)) goto done;
    }
    if (pool_on) {
        double w=seconds()-pool_wall;
        q_pool_profile(NULL);
        fprintf(stderr,"pool[decode]: jobs=%d locks=%d lock=%.3fs waits=%d wait=%.3fs wall=%.3fs\n",
                pool.jobs,pool.locks,pool.lock_s,pool.waits,pool.wait_s,w);
    }
    if (fputs(turn.held,stdout)<0) goto done;
    if (putchar('\n')==EOF || fflush(stdout)) goto done;
    bench_tokens(n,count,ready,first,end);
    if (bench_stats) {
        bench_stats->load_s=ready-start;
        bench_stats->estimate=e.estimate;
    }
    if (!quiet) fprintf(stderr,"load %.3fs, first token %.3fs, prefill %.2f tok/s, decode %.2f tok/s (%d tokens)\n",
        ready-start,first-start,n/(first-ready),count>1 && end>first ? (count-1)/(end-first) : 0.0,count);
    bad=0;
done:
    if (bad && q.state.w) fprintf(stderr,"Flash generation failed at position %d\n",q.state.pos);
    fs_free(&q);
    free(embeddings);
    free(ids);
    fs_unload(&e);
    return bad;
}
