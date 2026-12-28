#include "../kernels/fcuda.h"
#include "ftoken.h"
#include "qwen4.h"
#include "../timing.h"
#include <stdlib.h>
#include <unistd.h>

int flash_run(const char *path,const char *user,int limit,int context,int think,long budget,int cuda) {
    double start=seconds();
    Flash m;
    if (flash_open(&m,path)) return 1;
    FlashState s={0};
    s.model=&m;
    const FlashShape *p=m.shape;
    int bad=1,token,n;
    FlashTokens *t=NULL;
    int *ids=NULL;
    if (p->family==FLASH_HYBRID) {
        fprintf(stderr,"Requested Flash backend is unavailable\n");
        goto done;
    }
    if (!context) context=8192;
    if (context>m.context || context<1 || limit<1 || limit>=context) {
        fprintf(stderr,"Invalid Flash context or completion limit (maximum context %d)\n",m.context);
        goto done;
    }
    long cache=flash_cache(p,context),estimate=m.size+cache+4000000000L;
    if (!budget) budget=32000000000L;
    if (estimate>budget) {
        fprintf(stderr,"Flash estimated %ld bytes exceeds budget %ld (weights %ld, cache %ld, reserve 4000000000)\n",
                estimate,budget,m.size,cache);
        goto done;
    }
    t=ft_open(&m);
    ids=malloc(context*sizeof(int));
    if (!t || !ids) goto done;
    n=ft_prompt(t,user,think,ids,context-limit);
    if (n<1) {
        fprintf(stderr,"Invalid prompt or prompt plus -n exceeds context %d\n",context);
        goto done;
    }
    s.cap=n+limit-1;
    long bytes=sizeof(FlashWork)+flash_cache(p,s.cap);
    if (cuda) { if (fg_open(&s,bytes)) goto done; }
    else s.w=calloc(1,bytes);
    if (!s.w) goto done;
    long cpus=sysconf(_SC_NPROCESSORS_ONLN);
    if (!cuda) q_threads(cpus>16 ? 16 : cpus>0 ? cpus : 1);
    double ready=seconds();
    if (!quiet) fprintf(stderr,"%s %s %d prompt tokens, estimated %ld bytes at context %d\n",p->name,cuda ? "CUDA" : "CPU",n,estimate,context);
    for (int i=0;i<n;i++) if (flash_step(&s,ids[i],i==n-1 ? &token : NULL)) goto done;
    double first=seconds();
    int count=0;
    while (!ft_stop(t,token)) {
        if (fputs(ft_piece(t,token),stdout)<0 || fflush(stdout)) goto done;
        if (++count>=limit) break;
        if (flash_step(&s,token,&token)) goto done;
    }
    double end=seconds();
    if (putchar('\n')==EOF || fflush(stdout)) goto done;
    if (!quiet) fprintf(stderr,"load %.3fs, first token %.3fs, prefill %.2f tok/s, decode %.2f tok/s (%d tokens)\n",
        ready-start,first-start,n/(first-ready),count>1 ? (count-1)/(end-first) : 0.0,count);
    bad=0;
done:
    if (bad && s.w) fprintf(stderr,"Flash generation failed at position %d\n",s.pos);
    if (s.gpu) fg_close(&s);
    else free(s.w);
    free(ids);
    ft_close(t);
    flash_close(&m);
    return bad;
}
