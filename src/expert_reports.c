// One entry is one real router decision. A tiled decoder can visit
// several positions in one layer before advancing to the next layer.
#include "expert_reports.h"
#include "experts.h"
#include "output.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void expert_record(ExpertLog *log,int position,int layer,int token,const int *ids,const float *weights,int count) {
    if (log->bad) return;
    if (layer<0 || layer>=EXPERT_LAYERS || position<0 || position>=EXPERT_CONTEXT ||
        count<1 || count>EXPERT_K || count>log->width[layer] ||
        token<0 || token>=log->vocab->size || !log->vocab->words[token].spelling ||
        (log->visits[position] && log->tokens[position]!=token)) goto fail;
    if (log->count==log->capacity) {
        int n=log->capacity ? 2*log->capacity : 1024;
        if (n>EXPERT_CONTEXT*EXPERT_LAYERS) goto fail;
        ExpertRoute *p=realloc(log->routes,n*sizeof(*p));
        if (!p) goto fail;
        log->routes=p;
        log->capacity=n;
    }
    ExpertRoute *r=log->routes+log->count;
    double sum=0;
    for (int i=0;i<count;i++) {
        if (ids[i]<0 || ids[i]>=log->width[layer] || weights[i]<0 || !isfinite(weights[i])) goto fail;
        for (int j=0;j<i;j++) if (ids[j]==ids[i]) goto fail;
        r->ids[i]=ids[i];
        sum+=weights[i];
    }
    if (!(sum>0)) goto fail;
    // Inkling and GLM scale the whole routed block. Report each expert's
    // fraction of that block while retaining the router's selection order.
    for (int i=0;i<count;i++) r->weights[i]=weights[i]/sum;
    r->position=position;
    r->visit=log->visits[position]++;
    r->layer=layer;
    r->count=count;
    log->tokens[position]=token;
    if (position>=log->positions) log->positions=position+1;
    log->count++;
    return;
fail:
    log->bad=1;
}

static int chronological(const void *a,const void *b) {
    const ExpertRoute *x=a,*y=b;
    return x->position!=y->position ? x->position-y->position : x->visit-y->visit;
}

// Keep absolute positions even when only one phase is requested.
int expert_window(ExpertLog *log) {
    if (log->bad || log->prompt<1 || log->positions<log->prompt ||
        log->positions>log->prompt+log->generate) return 1;
    for (int i=0;i<log->positions;i++) if (!log->visits[i]) return 1;
    if (log->phase!=PHASE_ALL) {
        int n=0;
        for (int i=0;i<log->count;i++) {
            int prompt=log->routes[i].position<log->prompt;
            if (prompt==(log->phase==PHASE_PROMPT)) log->routes[n++]=log->routes[i];
        }
        log->count=n;
    }
    return 0;
}

void expert_header(const ExpertLog *log) {
    const char *phase=log->phase==PHASE_PROMPT ? "prompt" : log->phase==PHASE_DECODE ? "decode" : "all";
    if (cli_json) {
        printf("{\"top_k\":%d,\"expert_mass\":%d,\"phase\":\"%s\",\"positions\":%d,\"prompt_tokens\":%d,"
               "\"generated_tokens\":%d,\"generated\":[",log->k,log->mass,phase,log->positions,log->prompt,
               log->positions-log->prompt);
    } else if (log->generate) {
        printf("Prompt %d   Generated %d   Phase %s\n",log->prompt,log->positions-log->prompt,phase);
    }
    for (int i=log->prompt;i<log->positions;i++) {
        int id=log->tokens[i];
        if (cli_json) printf("%s{\"id\":%d,\"text\":",i==log->prompt ? "" : ",",id);
        else printf("%d=",id);
        print_word(log->vocab->words+id);
        if (cli_json) putchar('}');
        else putchar((i-log->prompt)%8==7 || i==log->positions-1 ? '\n' : ' ');
    }
    if (cli_json) fputs("],",stdout);
    if (log->chat) {
        if (cli_json) printf("\"chat_template\":\"qwen4\",\"prefix_tokens\":%d,",log->prefix);
        else printf("Qwen4 chat   %d prompt tokens   %d system prefix tokens\n",log->prompt,log->prefix);
    }
    if (log->capability) {
        if (cli_json) printf("\"capability\":\"%s\",\"%s\":%d,\"synthetic\":%s,",
                             log->capability,log->calls ? "tool_positions" : "marker_positions",
                             log->focused,log->synthetic ? "true" : "false");
        else if (log->calls) printf("Tool calls   %d positions including arguments\n",log->focused);
        else {
            printf("%s   %d marker positions   %s\n",log->capability,log->focused,
                   log->synthetic ? "synthetic control sequence" : "filtered in context");
            if (!log->focused) puts("No matching control IDs in this phase. Use --ids for exact markers.");
        }
    }
}

static int matches(const ExpertRoute *r,const ExpertFilter *f) {
    if (f->layer>=0 && f->layer!=r->layer) return 0;
    if (f->expert<0) return 1;
    for (int i=0;i<r->count;i++) if (r->ids[i]==f->expert) return 1;
    return 0;
}

static int expert_timeline(const ExpertLog *log,const ExpertFilter *f) {
    int matched=0,shown=0;
    for (int i=0;i<log->count;i++) matched+=matches(log->routes+i,f);
    if (cli_json) printf("\"matched\":%d,\"routes\":[",matched);
    else puts("PHASE    POS VISIT LAYER   TOKEN  EXPERT (ROUTED %) IN RANK ORDER");
    for (int i=0;i<log->count && (!f->limit || shown<f->limit);i++) {
        const ExpertRoute *r=log->routes+i;
        if (!matches(r,f)) continue;
        int token=log->tokens[r->position];
        const char *phase=r->position<log->prompt ? "prompt" : "decode";
        const Word *w=log->vocab->words+token;
        if (cli_json) {
            printf("%s{\"position\":%d,\"phase\":\"%s\",\"visit\":%d,\"layer\":%d,\"token\":%d,\"text\":",
                   shown ? "," : "",r->position,phase,r->visit,r->layer,token);
            print_word(w);
            printf(",\"group\":\"%s\",\"selected\":%s,\"experts\":[",word_group(w->group),w->selected ? "true" : "false");
        } else printf("%-6s %5d %5d %5d %7d ",phase,r->position,r->visit,r->layer,token);
        for (int j=0;j<r->count;j++) {
            if (cli_json) printf("%s{\"id\":%d,\"weight\":%.9g}",j ? "," : "",r->ids[j],r->weights[j]);
            else printf(" %3d(%4.1f)",r->ids[j],100.0*r->weights[j]);
        }
        if (cli_json) fputs("]}",stdout);
        else { fputs("  ",stdout); print_word(w); putchar('\n'); }
        shown++;
    }
    if (cli_json) putchar(']');
    else printf("Showing %d of %d routes at %d input positions\n",shown,matched,log->positions);
    return ferror(stdout);
}

typedef struct {
    int id,hits,prompt,first,kept,controls;
    double mass;
} Usage;

static int busiest(const void *a,const void *b) {
    const Usage *x=a,*y=b;
    if (x->hits!=y->hits) return y->hits-x->hits;
    if (x->mass!=y->mass) return x->mass>y->mass ? -1 : 1;
    return x->id-y->id;
}

// Membership lists cover the whole layer even if only one ranked row
// is requested. Keep ID order for compact, copyable text ranges.
static void membership(const char *label,const int *ids,int count) {
    if (cli_json) {
        printf("\"%s\":[",label);
        for (int i=0;i<count;i++) printf("%s%d",i ? "," : "",ids[i]);
        fputs("],",stdout);
    } else {
        printf("  %-12s %3d  ",label,count);
        int col=20;
        for (int i=0;i<count;i++) {
            int start=ids[i];
            if (i) { putchar(','); col++; }
            if (col>88) { printf("\n%20s",""); col=20; }
            col+=printf("%d",start);
            while (i+1<count && ids[i+1]==ids[i]+1) i++;
            if (start!=ids[i]) col+=printf("-%d",ids[i]);
        }
        putchar('\n');
    }
}

static void usage_layer(const ExpertLog *log,const ExpertFilter *f,int layer,int decisions,Usage *rows) {
    int active[EXPERT_WIDTH],unseen[EXPERT_WIDTH],masked[EXPERT_WIDTH];
    int width=log->width[layer],a=0,u=0,m=0;
    for (int i=0;i<width;i++) {
        rows[i].id=i;
        if (expert_policy.drop[layer][i]) masked[m++]=i;
        else if (rows[i].hits) active[a++]=i;
        else unseen[u++]=i;
    }
    qsort(rows,width,sizeof(Usage),busiest);
    if (log->brief && !cli_json) {
        printf("%5d %7d %7d  ",layer,decisions,a);
        int shown=0;
        for (int i=0;i<a && (!f->limit || shown<f->limit);i++) {
            if (f->expert>=0 && f->expert!=rows[i].id) continue;
            if (shown && !(shown%8)) printf("\n%23s","");
            printf(" %3d×%d",rows[i].id,rows[i].hits);
            shown++;
        }
        if (f->expert<0 && shown<a) printf("  +%d",a-shown);
        else if (!shown) putchar('-');
        putchar('\n');
        return;
    }
    if (cli_json) printf("{\"layer\":%d,\"width\":%d,\"decisions\":%d,",layer,width,decisions);
    else printf("\nLayer %d   %d decisions   %d experts\n",layer,decisions,width);
    membership("active",active,a);
    membership("unobserved",unseen,u);
    membership("masked",masked,m);
    if (cli_json) fputs("\"experts\":[",stdout);
    else puts("   ID    HITS  PROMPT  DECODE   FIRST    KEPT   CTRL   COVER%   SHARE%");
    int shown=0;
    for (int i=0;i<width && (!f->limit || shown<f->limit);i++) {
        const Usage *r=rows+i;
        if (f->expert>=0 ? f->expert!=r->id : !r->hits) continue;
        double coverage=decisions ? (double)r->hits/decisions : 0;
        double share=decisions ? r->mass/decisions : 0;
        int decode=r->hits-r->prompt;
        if (cli_json) {
            printf("%s{\"expert\":%d,\"hits\":%d,\"prompt_hits\":%d,\"decode_hits\":%d,\"first\":%d,"
                   "\"selected\":%d,\"discarded\":%d,\"special\":%d,\"coverage\":%.9g,\"share\":%.9g}",
                   shown ? "," : "",r->id,r->hits,r->prompt,decode,r->first,r->kept,r->hits-r->kept,
                   r->controls,coverage,share);
        } else printf("%5d %7d %7d %7d %7d %7d %6d %8.2f %8.2f\n",r->id,r->hits,r->prompt,
                      decode,r->first,r->kept,r->controls,100*coverage,100*share);
        shown++;
    }
    if (cli_json) fputs("]}",stdout);
}

static int expert_usage(const ExpertLog *log,const ExpertFilter *f) {
    int decisions[EXPERT_LAYERS]={0};
    Usage *stats=calloc(EXPERT_LAYERS*EXPERT_WIDTH,sizeof(Usage));
    if (!stats) return 1;
    for (int i=0;i<log->count;i++) {
        const ExpertRoute *r=log->routes+i;
        const Word *w=log->vocab->words+log->tokens[r->position];
        decisions[r->layer]++;
        for (int j=0;j<r->count;j++) {
            Usage *u=stats+r->layer*EXPERT_WIDTH+r->ids[j];
            u->hits++;
            u->prompt+=r->position<log->prompt;
            u->first+=j==0;
            u->kept+=w->selected;
            u->controls+=w->kind!=NULL;
            u->mass+=r->weights[j];
        }
    }
    if (cli_json) fputs("\"layers\":[",stdout);
    else if (log->brief) puts("LAYER  ROUTES  ACTIVE   EXPERT × HITS");
    int shown=0;
    for (int l=0;l<EXPERT_LAYERS;l++) {
        if (!log->width[l] || (f->layer>=0 && f->layer!=l) || f->expert>=log->width[l]) continue;
        if (cli_json && shown) putchar(',');
        usage_layer(log,f,l,decisions[l],stats+l*EXPERT_WIDTH);
        shown++;
    }
    free(stats);
    if (cli_json) putchar(']');
    return ferror(stdout);
}

// Process one layer at a time. Even at 256 experts, storage for joint
// counts and sorting stays independent of the number of routed layers.
typedef struct {
    int decisions,left[EXPERT_WIDTH],right[EXPERT_WIDTH];
    int joint[EXPERT_WIDTH][EXPERT_WIDTH];
} PairCounts;

typedef struct {
    int a,b,hits;
    double score;
} Pair;

static int strongest(const void *a,const void *b) {
    const Pair *x=a,*y=b;
    if (x->score!=y->score) return x->score>y->score ? -1 : 1;
    if (x->hits!=y->hits) return y->hits-x->hits;
    return x->a!=y->a ? x->a-y->a : x->b-y->b;
}

static void count_pairs(PairCounts *c,const ExpertRoute *r,const ExpertRoute *next) {
    c->decisions++;
    for (int j=0;j<next->count;j++) c->right[next->ids[j]]++;
    for (int i=0;i<r->count;i++) {
        int a=r->ids[i];
        c->left[a]++;
        for (int j=0;j<next->count;j++)
            if (r!=next || i!=j) c->joint[a][next->ids[j]]++;
    }
}

static void show_pairs(const ExpertFilter *f,const PairCounts *c,Pair *pairs,const int *width,int layer,int next) {
    int n=0;
    for (int a=0;a<width[layer];a++) {
        if (f->expert>=0 && a!=f->expert) continue;
        // Only same-decision pairs without an anchor are unordered.
        int first=next>=0 || f->expert>=0 ? 0 : a+1;
        for (int b=first;b<width[next>=0 ? next : layer];b++) {
            int joint=c->joint[a][b];
            if (joint<f->minimum) continue;
            int x=c->left[a],y=c->right[b];
            double score=joint;
            if (f->sort==BY_OVERLAP) score=(double)joint/(x+y-joint);
            if (f->sort==BY_LIFT) score=(double)joint*c->decisions/((double)x*y);
            pairs[n++]=(Pair){a,b,joint,score};
        }
    }
    qsort(pairs,n,sizeof(Pair),strongest);
    if (cli_json) {
        printf("{\"layer\":%d,",layer);
        if (next>=0) printf("\"next_layer\":%d,",next);
        printf("\"decisions\":%d,\"matched\":%d,\"pairs\":[",c->decisions,n);
    } else {
        printf("\nLayer %d",layer);
        if (next>=0) printf(" -> %d",next);
        printf("   %d decisions   %d matching pairs\n"
               "   A    B   JOINT   A HITS   B HITS    B|A%%    A|B%%   JACCARD     LIFT\n",c->decisions,n);
    }
    for (int i=0;i<n && (!f->limit || i<f->limit);i++) {
        int a=pairs[i].a,b=pairs[i].b,hits=pairs[i].hits;
        int x=c->left[a],y=c->right[b];
        double ab=(double)hits/x,ba=(double)hits/y;
        double overlap=(double)hits/(x+y-hits),lift=ab*c->decisions/y;
        if (cli_json)
            printf("%s{\"a\":%d,\"b\":%d,\"hits\":%d,\"a_hits\":%d,\"b_hits\":%d,\"p_b_given_a\":%.9g,"
                   "\"p_a_given_b\":%.9g,\"jaccard\":%.9g,\"lift\":%.9g}",i ? "," : "",a,b,hits,x,y,ab,ba,overlap,lift);
        else printf("%4d %4d %7d %8d %8d %7.2f %7.2f %9.3f %8.2f\n",a,b,hits,x,y,100*ab,100*ba,overlap,lift);
    }
    if (cli_json) fputs("]}",stdout);
}

static int expert_pairs(const ExpertLog *log,const ExpertFilter *f,int transitions) {
    // A recurrent layer can have different successors on different
    // visits. Give each ordered layer pair its own denominator.
    int stride=transitions ? EXPERT_LAYERS : 1;
    int *heads=calloc(EXPERT_LAYERS*stride,sizeof(int));
    PairCounts *counts=malloc(sizeof(*counts));
    Pair *pairs=malloc(EXPERT_WIDTH*EXPERT_WIDTH*sizeof(*pairs));
    int *prev=malloc((log->count+1)*sizeof(*prev));
    if (!heads || !counts || !pairs || !prev) {
        free(heads); free(counts); free(pairs); free(prev);
        return 1;
    }
    for (int i=0;i<log->count;i++) {
        const ExpertRoute *r=log->routes+i;
        int group=r->layer*stride;
        if (transitions) {
            if (i+1>=log->count || r[1].position!=r->position) continue;
            group+=r[1].layer;
        }
        prev[i]=heads[group];
        heads[group]=i+1;
    }
    if (cli_json) printf("\"kind\":\"%s\",\"min_hits\":%d,\"layers\":[",
                         transitions ? "next_layer" : "coactivation",f->minimum);
    int shown=0;
    for (int l=0;l<EXPERT_LAYERS;l++) {
        if (!log->width[l] || (f->layer>=0 && f->layer!=l) || f->expert>=log->width[l]) continue;
        for (int b=0;b<stride;b++) {
            int head=heads[l*stride+b];
            if (transitions && !head) continue;
            memset(counts,0,sizeof(*counts));
            for (int j=head;j;j=prev[j-1]) {
                const ExpertRoute *r=log->routes+j-1;
                count_pairs(counts,r,transitions ? r+1 : r);
            }
            if (cli_json && shown) putchar(',');
            show_pairs(f,counts,pairs,log->width,l,transitions ? b : -1);
            shown++;
        }
    }
    free(heads);
    free(counts);
    free(pairs);
    free(prev);
    if (cli_json) putchar(']');
    else if (!shown) puts("No successive routed layers in this selection.");
    return ferror(stdout);
}

// A combined report uses the same positions and coefficients in every
// section. Print the generated pieces once, even for long continuations.
int expert_render(ExpertLog *log,const ExpertFilter *filter,int view) {
    const char *names[]={NULL,"trace","usage","pairs","transitions"};
    if (view==TIMELINE || view==TRANSITIONS || view==EXPERT_REPORT)
        qsort(log->routes,log->count,sizeof(ExpertRoute),chronological);
    expert_header(log);
    for (int i=TIMELINE;i<=TRANSITIONS;i++) {
        if (view!=EXPERT_REPORT && view!=i) continue;
        if (view==EXPERT_REPORT) {
            if (cli_json) printf("%s\"%s\":{",i==TIMELINE ? "" : ",",names[i]);
            else printf("\n== %s ==\n",names[i]);
        }
        int bad=i==TIMELINE ? expert_timeline(log,filter) :
                i==USAGE ? expert_usage(log,filter) : expert_pairs(log,filter,i==TRANSITIONS);
        if (bad) return 1;
        if (cli_json && view==EXPERT_REPORT) putchar('}');
    }
    if (cli_json) puts("}");
    return ferror(stdout);
}
