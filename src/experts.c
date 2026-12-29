// Inventory reads only model metadata. Token associations come from actual
// routing decisions in a forward pass, never from a guessed expert label.
#include "experts.h"
#include "capabilities.h"
#include "expert_reports.h"
#include "cli.h"
#include "config.h"
#include "output.h"
#include "pull.h"
#include "timing.h"
#include "vocabulary.h"
#include "models/fsession.h"
#include "models/gptrun.h"
#include "models/inkling.h"
#include "models/qchat.h"
#include "models/qtoken.h"
#include "models/qwen4.h"
#include "models/safetensors.h"
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { LAYERS=EXPERT_LAYERS, EXPERTS=EXPERT_WIDTH, CONTEXT=EXPERT_CONTEXT };
typedef struct {
    int width[LAYERS], k, snapshot, gpt, ink;
    char path[1024], tokenizer[1024];
    Config cfg;
} Layout;

static int snapshot_layout(Layout *m) {
    char path[1200];
    snprintf(path,sizeof(path),"%s/config.json",m->path);
    TensorFile f;
    if (tensor_open(&f,path,1)) return 1;
    Json *j=&f.json;
    size_t text=json_get(j,1,"text_config");
    if (!text) text=1;
    long layers=json_integer(j,json_get(j,text,"num_hidden_layers"));
    long width=json_integer(j,json_get(j,text,"num_experts"));
    long k=json_integer(j,json_get(j,text,"num_experts_per_tok"));
    size_t per=json_get(j,text,"exuo_experts_per_layer");
    int bad=layers<=0 || layers>LAYERS || k<=0 || k>width || width>EXPERTS;
    size_t next=json_first(j,per);
    for (int l=0;!bad && l<layers;l++) {
        long n=per ? json_integer(j,next) : width;
        if (n<k || n>width) bad=1;
        else m->width[l]=n;
        if (next) next=json_next(j,per,next);
    }
    tensor_close(&f);
    if (bad || next) return 1;
    m->k=k;
    return 0;
}

static int expert_meta(FILE *f,const char *key,unsigned type,void *arg) {
    const char *suffix=strrchr(key,'.');
    if (!suffix || strcmp(suffix,".expert_used_count")) return 0;
    Layout *m=arg;
    if (type!=4 || fread(&m->k,4,1,f)!=1 || m->k<1 || m->k>EXPERTS) return -1;
    return 1;
}

static int layout(Layout *m,const char *source) {
    char cache[1024];
    const char *path=model_path(source,cache);
    if (!path) return 1;
    struct stat st;
    const char *ext=strrchr(path,'.');
    if (!stat(path,&st) && S_ISDIR(st.st_mode)) m->snapshot=1;
    else if (!strcmp(path,"inkling:sq15") || (ext && !strcmp(ext,".strata"))) m->ink=1;
    else if (!gguf_magic(path)) {
        Config *cfg=&m->cfg;
        if (read_config(path,cfg) || !*cfg->weights) return 1;
        m->snapshot=cfg->snapshot;
        m->ink=cfg->profile==PROFILE_INKLING;
        path=model_path(cfg->weights,cache);
        if (!path) return 1;
    }
    if (strlen(path)>=sizeof(m->path)) return 1;
    strcpy(m->path,path);
    if (m->snapshot) {
        strcpy(m->tokenizer,*m->cfg.tokenizer ? m->cfg.tokenizer : path);
        return snapshot_layout(m);
    }
    if (m->ink) {
        for (int i=0;i<24;i++) m->width[i]=128;
        m->k=8;
        return 0;
    }
    FILE *f=fopen(path,"rb");
    if (!f) return 1;
    GgufInfo info;
    int bad=gguf_header(f,&info,expert_meta,m);
    m->gpt=!strcmp(info.arch,"gptoss") || !strcmp(info.arch,"gpt-oss");
    int found=0;
    for (long i=0;!bad && i<info.tensors;i++) {
        GgufTensor t;
        if (gguf_tensor(f,info.alignment,&t)) { bad=1; break; }
        if (strncmp(t.name,"blk.",4)) continue;
        char *end;
        long l=strtol(t.name+4,&end,10);
        if (strcmp(end,".ffn_gate_inp.weight")) continue;
        if (end==t.name+4 || l<0 || l>=LAYERS || m->width[l] || t.rank!=2 ||
            t.dim[1]>EXPERTS || t.dim[1]<m->k) { bad=1; break; }
        m->width[l]=t.dim[1];
        found++;
    }
    fclose(f);
    return bad || !found;
}

typedef struct { int key,token; } Hit;
typedef struct { int token,count; } Frequency;
static ExpertLog trace;

static void observe(int position,int layer,int token,const int *ids,const float *weights,int count) {
    expert_record(&trace,position,layer,token,ids,weights,count);
}

// An explicit probe is a sequence. Preserve duplicates and ordering,
// and insert no template markers, even for GPT-OSS.
static int sequence(const Vocabulary *v,const char *s,int *ids) {
    int n=0;
    for (;;) {
        if (*s<'0' || *s>'9') return 0;
        char *end;
        long a=strtol(s,&end,10),b=a;
        if (*end=='-' && end[1]>='0' && end[1]<='9') b=strtol(end+1,&end,10);
        if (b<a || b>=v->size || b-a>=CONTEXT-n || (*end && *end!=',')) return 0;
        for (long i=a;i<=b;i++) {
            if (!v->words[i].spelling) return 0;
            ids[n++]=i;
        }
        if (!*end) return n;
        s=end+1;
    }
}

static int probe(const Layout *m,const char *prompt,const char *input,int device) {
    int ids[CONTEXT];
    int generate=trace.generate;
    int n=input ? sequence(trace.vocab,input,ids) : 0;
    if (!input && !prompt && trace.capability) {
        int cap=capability_id(trace.capability);
        for (int i=0;i<trace.vocab->size;i++) if (capability_marker(trace.vocab->words+i)==cap) {
            if (n==CONTEXT-generate) {
                fprintf(stderr,"Too many markers. Choose a subset with --ids\n");
                return 1;
            }
            ids[n++]=i;
        }
        if (!n) {
            fprintf(stderr,"No %s markers in this tokenizer\n",trace.capability);
            return 1;
        }
        trace.synthetic=1;
    }
    if (input && !n) {
        fprintf(stderr,"Use --ids with up to %d valid IDs or inclusive ranges separated by commas\n",CONTEXT);
        return 1;
    }
    if (device<0) device=m->gpt ? DEVICE_CUDA : m->cfg.device;
    if (device<0 || device==DEVICE_METAL) device=DEVICE_CPU;
    int threads=m->cfg.threads ? m->cfg.threads : 8;
    q_threads(threads);
    quiet=1;
    if (m->snapshot) {
        if (device==DEVICE_HIP) { fprintf(stderr,"Use CPU or CUDA for Qwen4 probes\n"); return 1; }
        q_context=CONTEXT;
        q_expert_mass=trace.mass;
        if (q_load(m->path) || qtoken_load(m->tokenizer,q_vocab(),q_eos()) ||
            (device==DEVICE_CUDA && q_cuda())) return 1;
        QTokens t={0};
        QState *s=q_new();
        float *logits=malloc(q_vocab()*sizeof(float));
        int bad=!s || !logits || (!n && q_tokens(&t,CONTEXT));
        if (!bad && trace.chat) {
            QChat chat={0};
            const char *error=q_chat(&chat,&t,prompt);
            if (error) { fprintf(stderr,"%s\n",error); bad=1; }
            trace.prefix=chat.prefix;
            json_free(&chat.json);
        } else if (!bad && !n) bad=q_text(&t,prompt);
        trace.prompt=n ? n : t.count;
        int next=bad || trace.prompt>CONTEXT-generate ? -1 :
            q_prefill(s,n ? ids : t.ids,trace.prompt,logits);
        for (int i=0;i<generate && next>=0 && next!=q_eos() && next!=q_eos()+2;i++)
            next=q_step(s,next,i+1<generate,logits);
        q_tokens_free(&t);
        free(logits);
        q_free(s);
        return next<0;
    }
    if (m->ink) {
        InkOptions o={.device=device,.context=CONTEXT,.threads=threads,.limit=generate,.raw=1,
                      .probe_ids=n ? ids : NULL,.probe_count=n,.probe_prompt=&trace.prompt};
        return ink_run(m->path,n ? "" : prompt,&o);
    }
    if (m->gpt) {
        if (device!=DEVICE_CUDA && device!=DEVICE_HIP) {
            fprintf(stderr,"Use CUDA or HIP for GPT-OSS probes\n"); return 1;
        }
        if (gpt_start(m->path,device,CONTEXT,0)) return 1;
        trace.prompt=gpt_probe(prompt,n ? ids : NULL,n,generate);
        gpt_end();
        return trace.prompt<1;
    }
    FlashEngine engine;
    FlashSession session={0};
    if (fs_load(&engine,m->path,CONTEXT,device,m->cfg.memory_bytes,1)) return 1;
    if (!n) n=ft_raw(engine.tokens,prompt,ids,CONTEXT);
    trace.prompt=n;
    int bad=n<1 || n>CONTEXT-generate || fs_allocate(&session,&engine,n+generate,NULL) || fs_bind(&session);
    int next=0;
    for (int i=0;!bad && i<n;i++)
        bad=flash_step(&session.state,ids[i],generate && i==n-1 ? &next : NULL);
    for (int i=0;!bad && i<generate && !ft_stop(engine.tokens,next);i++)
        bad=flash_step(&session.state,next,i+1<generate ? &next : NULL);
    fs_free(&session);
    fs_unload(&engine);
    return bad;
}

// Keep the full causal context for inference. The Qwen4 system prefix
// contains a sample function call which is not an assistant action.
static void capability_window(int cap) {
    unsigned char keep[CONTEXT]={0};
    int calling=0;
    for (int p=0;p<trace.positions;p++) {
        int id=trace.tokens[p];
        if (trace.calls) {
            if (p<trace.prefix) continue;
            if (id==q_control(Q_CALL)) calling=1;
            keep[p]=calling;
            if (id==q_control(Q_CALL_END)) calling=0;
        } else keep[p]=capability_marker(trace.vocab->words+id)==cap;
    }
    int n=0;
    for (int i=0;i<trace.count;i++) {
        ExpertRoute *r=trace.routes+i;
        if (!keep[r->position]) continue;
        if (!r->visit) trace.focused++;
        trace.routes[n++]=*r;
    }
    trace.count=n;
}

static int by_expert(const void *a,const void *b) {
    const Hit *x=a,*y=b;
    return x->key!=y->key ? x->key-y->key : x->token-y->token;
}

static int by_count(const void *a,const void *b) {
    const Frequency *x=a,*y=b;
    return x->count!=y->count ? y->count-x->count : x->token-y->token;
}

static void row(const Hit *hits,int layer,int expert,int start,int end,int limit,Frequency *freq) {
    int groups[64]={0},distinct=0,selected=0;
    for (int i=start;i<end;) {
        int token=hits[i].token,j=i+1;
        while (j<end && hits[j].token==token) j++;
        const Word *w=trace.vocab->words+token;
        groups[w->group]+=j-i;
        if (w->selected) selected+=j-i;
        freq[distinct++]=(Frequency){token,j-i};
        i=j;
    }
    qsort(freq,distinct,sizeof(Frequency),by_count);
    if (cli_json) printf("{\"layer\":%d,\"expert\":%d,\"hits\":%d,\"selected\":%d,\"distinct\":%d,\"groups\":{",
                         layer,expert,end-start,selected,distinct);
    else printf("%5d %7d %7d %7d  ",layer,expert,end-start,selected);
    int n=0;
    for (int i=0;i<64;i++) if (groups[i]) {
        if (cli_json) printf("%s\"%s\":%d",n ? "," : "",word_group(i),groups[i]);
        else printf("%s%s=%d",n ? ", " : "",word_group(i),groups[i]);
        n++;
    }
    if (cli_json) fputs("},\"tokens\":[",stdout);
    else fputs(distinct ? "  " : "unobserved",stdout);
    for (int i=0;i<distinct && (!limit || i<limit);i++) {
        int id=freq[i].token;
        const Word *w=trace.vocab->words+id;
        if (cli_json) printf("%s{\"id\":%d,\"hits\":%d,\"group\":\"%s\",\"selected\":%s,\"text\":",
                             i ? "," : "",id,freq[i].count,word_group(w->group),w->selected ? "true" : "false");
        else printf(" %d=",id);
        print_word(w);
        if (cli_json) putchar('}');
        else if (freq[i].count>1) printf("×%d",freq[i].count);
    }
    if (cli_json) fputs("]}",stdout);
    else putchar('\n');
}

static int report(const Layout *m,int layer,int expert,int limit,int measured) {
    Frequency *freq=NULL;
    Hit *hits=NULL;
    int total=0;
    if (measured) {
        hits=malloc(((size_t)trace.count*EXPERT_K+1)*sizeof(Hit));
        if (!hits) return 1;
        for (int i=0;i<trace.count;i++) {
            const ExpertRoute *r=trace.routes+i;
            if (layer>=0 && layer!=r->layer) continue;
            for (int j=0;j<r->count;j++) if (expert<0 || expert==r->ids[j])
                hits[total++]=(Hit){r->layer*EXPERTS+r->ids[j],trace.tokens[r->position]};
        }
        qsort(hits,total,sizeof(Hit),by_expert);
        freq=malloc(trace.positions*sizeof(Frequency));
        if (!freq) { free(hits); return 1; }
    }
    if (measured) expert_header(&trace);
    if (cli_json && measured) fputs("\"experts\":[",stdout);
    else if (cli_json) printf("{\"top_k\":%d,\"layers\":[",m->k);
    else if (measured) puts("LAYER  EXPERT    HITS    KEPT  SCRIPT COUNTS  TOKEN ID=TEXT");
    else puts("LAYER   COUNT   TOP-K   EXPERT IDS");
    int pos=0,printed=0;
    for (int l=0;l<LAYERS;l++) {
        int width=m->width[l];
        if (!width || (layer>=0 && l!=layer) || expert>=width) continue;
        if (!measured) {
            if (cli_json) {
                printf("%s{\"layer\":%d,\"count\":%d,\"experts\":[",printed ? "," : "",l,width);
                for (int i=0;i<width;i++) printf("%s%d",i ? "," : "",i);
                fputs("]}",stdout);
            } else printf("%5d %7d %7d   0-%d\n",l,width,m->k,width-1);
            printed++;
            continue;
        }
        for (int e=0;e<width;e++) {
            if (expert>=0 && expert!=e) continue;
            int key=l*EXPERTS+e;
            while (pos<total && hits[pos].key<key) pos++;
            int start=pos;
            while (pos<total && hits[pos].key==key) pos++;
            if (trace.capability && expert<0 && start==pos) continue;
            if (cli_json && printed) putchar(',');
            row(hits,l,e,start,pos,limit,freq);
            printed++;
        }
    }
    free(hits);
    free(freq);
    if (cli_json) puts("]}");
    return (!printed && !trace.capability) || ferror(stdout);
}

// A single retained token (including a control token) vetoes an exclusion.
// Lack of observations never counts as evidence for removing an expert.
static int suggest(const Layout *m,int layer,int expert,int minimum) {
    if (!m->k) return 1;
    int *counts=calloc(LAYERS*EXPERTS,sizeof(int));
    if (!counts) return 1;
    for (int i=0;i<trace.count;i++) {
        const ExpertRoute *r=trace.routes+i;
        int keep=trace.vocab->words[trace.tokens[r->position]].selected;
        for (int j=0;j<r->count;j++) {
            int key=r->layer*EXPERTS+r->ids[j];
            if (keep) counts[key]=-1;
            else if (counts[key]>=0) counts[key]++;
        }
    }
    if (cli_json) {
        expert_header(&trace);
        fputs("\"drop_experts\":\"",stdout);
    }
    int n=0;
    for (int l=0;l<LAYERS;l++) {
        if (!m->width[l] || (layer>=0 && layer!=l)) continue;
        Frequency candidates[EXPERTS];
        int size=0;
        for (int e=0;e<m->width[l];e++) {
            int hits=counts[l*EXPERTS+e];
            if (hits>=minimum && (expert<0 || expert==e))
                candidates[size++]=(Frequency){e,hits};
        }
        qsort(candidates,size,sizeof(Frequency),by_count);
        for (int i=0;i<size && i<m->width[l]-m->k;i++)
            printf("%s%d:%d",n++ ? "," : "",l,candidates[i].token);
    }
    free(counts);
    if (cli_json) printf("\",\"count\":%d,\"min_hits\":%d}",n,minimum);
    putchar('\n');
    return ferror(stdout);
}

static char *corpus(const char *file) {
    FILE *f=!strcmp(file,"-") ? stdin : fopen(file,"rb");
    if (!f) { perror(file); return NULL; }
    char *text=malloc(1048577);
    size_t n=text ? fread(text,1,1048577,f) : 0;
    if (!n || n>1048576 || ferror(f) || memchr(text,0,n)) { free(text); text=NULL; }
    else text[n]=0;
    if (f!=stdin) fclose(f);
    return text;
}

// IDs without a layer apply to every routed layer. Validate the entire
// selection before inference, including nonuniform compact checkpoints.
static int parse_policy(const Layout *m,const char *drop,const char *top) {
    if (!drop && !top) return 0;
    if (m->k<1 || (m->gpt && m->k!=4) || (m->snapshot && m->k!=8)) {
        fprintf(stderr,"Unsupported expert count for this router\n");
        return 1;
    }
    ExpertPolicy *p=&expert_policy;
    int width=m->k;
    if (top) {
        char *end;
        long n=strtol(top,&end,10);
        if (!*top || *end || n<1 || n>width || (m->snapshot && n!=4 && n!=6 && n!=8)) {
            fprintf(stderr,"Invalid --expert-top. Use 1 to %d (Qwen4 supports 4, 6 or 8).\n",width);
            return 1;
        }
        p->top=width=n;
    }
    const char *s=drop;
    while (s) {
        if (*s<'0' || *s>'9') goto bad;
        char *end;
        long a=strtol(s,&end,10),layer=-1;
        if (*end==':') {
            layer=a;
            if (layer>=LAYERS || !m->width[layer] || end[1]<'0' || end[1]>'9') goto bad;
            a=strtol(end+1,&end,10);
        }
        long b=a;
        if (*end=='-' && end[1]>='0' && end[1]<='9') b=strtol(end+1,&end,10);
        if (b<a || b>=EXPERTS || (*end && *end!=',')) goto bad;
        for (int l=0;l<LAYERS;l++) {
            if (!m->width[l] || (layer>=0 && layer!=l)) continue;
            if (b>=m->width[l]) goto bad;
            for (int e=a;e<=b;e++) {
                if (p->drop[l][e]) goto bad;
                p->drop[l][e]=1;
                if (++p->masked[l]>m->width[l]-width) goto bad;
            }
        }
        s=*end ? end+1 : NULL;
    }
    p->active=1;
    return 0;
bad:
    fprintf(stderr,"Invalid --drop-experts. Use [layer:]id[-id] separated by commas and leave at least %d per layer.\n",width);
    return 1;
}

static int policy(const Layout *m,const char *drop,const char *top) {
    if (!drop || *drop!='@') return parse_policy(m,drop,top);
    char *list=corpus(drop+1);
    if (!list) return 1;
    size_t n=strlen(list);
    while (n && (list[n-1]=='\n' || list[n-1]=='\r')) list[--n]=0;
    int bad=parse_policy(m,list,top);
    free(list);
    return bad;
}

int expert_configure(const char *source,const char *drop,const char *top) {
    Layout m={0};
    if (layout(&m,source) || !m.k || (!m.snapshot && !m.gpt && !m.ink && m.k!=4 && m.k!=8)) {
        fprintf(stderr,"Expert overrides require a supported local mixture-of-experts model\n");
        return 1;
    }
    if (policy(&m,drop,top)) return 1;
    if (!quiet) fprintf(stderr,"Experimental expert routing enabled. Answers can change.\n");
    return 0;
}

static int number(const char *s,int min,int max,int *value) {
    char *end;
    long n=strtol(s,&end,10);
    if (*value>=0 || s==end || *end || n<min || n>max) return 1;
    *value=n;
    return 0;
}

int inspect_experts(int argc,char **argv) {
    int layer=-1,expert=-1,limit=-1,device=-1,sample=0,minimum=-1,view=VOCABULARY;
    int generate=-1,phase=-1,mass=-1,min_hits=-1,sort=-1,cap=0;
    const char *drop=NULL,*top=NULL;
    const char *source=NULL,*prompt=NULL,*file=NULL,*spec=NULL,*input=NULL;
    for (int i=2;i<argc;i++) {
        const char *s=argv[i];
        if (!strcmp(s,"--experts")) continue;
        if (!strcmp(s,"--cap") && !cap && i+1<argc) {
            cap=capability_id(argv[++i]);
            if (!cap) return 1;
            continue;
        }
        if (!strcmp(s,"--expert-vocab")) sample=1;
        else if ((!strcmp(s,"--expert-report") || !strcmp(s,"--report")) && !view) view=EXPERT_REPORT;
        else if ((!strcmp(s,"--expert-trace") || !strcmp(s,"--trace")) && !view) view=TIMELINE;
        else if ((!strcmp(s,"--expert-usage") || !strcmp(s,"--usage")) && !view) view=USAGE;
        else if ((!strcmp(s,"--expert-pairs") || !strcmp(s,"--pairs") ||
                  !strcmp(s,"--expert-relations") || !strcmp(s,"--relations")) && !view) view=PAIRS;
        else if ((!strcmp(s,"--expert-transitions") || !strcmp(s,"--transitions")) && !view) view=TRANSITIONS;
        else if (!strcmp(s,"--drop-experts") && !drop && i+1<argc) drop=argv[++i];
        else if (!strcmp(s,"--expert-top") && !top && i+1<argc) top=argv[++i];
        else if (!strcmp(s,"--prompt") && !file && !prompt && i+1<argc) prompt=argv[++i];
        else if (!strcmp(s,"--file") && !file && !prompt && i+1<argc) file=argv[++i];
        else if (!strcmp(s,"--chat") && !file && !prompt && i+1<argc) {
            trace.chat=1;
            file=argv[++i];
        }
        else if (!strcmp(s,"--tool-calls") && !trace.calls) trace.calls=1;
        else if (!strcmp(s,"--ids") && !input && i+1<argc) input=argv[++i];
        else if (!strcmp(s,"--vocab") && !spec && i+1<argc) spec=argv[++i];
        else if (!strcmp(s,"--phase") && phase<0 && i+1<argc) {
            const char *name=argv[++i];
            if (!strcmp(name,"all")) phase=PHASE_ALL;
            else if (!strcmp(name,"prompt")) phase=PHASE_PROMPT;
            else if (!strcmp(name,"decode")) phase=PHASE_DECODE;
            else goto usage;
        } else if (!strcmp(s,"--sort") && sort<0 && i+1<argc) {
            const char *name=argv[++i];
            if (!strcmp(name,"hits")) sort=BY_HITS;
            else if (!strcmp(name,"jaccard")) sort=BY_OVERLAP;
            else if (!strcmp(name,"lift")) sort=BY_LIFT;
            else goto usage;
        } else if (!strcmp(s,"--min-hits") && i+1<argc) {
            if (number(argv[++i],1,1048576,&min_hits)) goto usage;
        } else if (!strcmp(s,"--no-expert-mass") && mass<0) mass=0;
        else if (!strcmp(s,"--expert-mass") && i+1<argc) {
            if (number(argv[++i],50,99,&mass)) goto usage;
        } else if ((!strcmp(s,"--generate") || !strcmp(s,"-n")) && i+1<argc) {
            if (number(argv[++i],1,CONTEXT-1,&generate)) goto usage;
        } else if (!strcmp(s,"--layer") && i+1<argc) {
            if (number(argv[++i],0,LAYERS-1,&layer)) goto usage;
        } else if (!strcmp(s,"--expert") && i+1<argc) {
            if (number(argv[++i],0,EXPERTS-1,&expert)) goto usage;
        } else if (!strcmp(s,"--limit") && i+1<argc) {
            if (number(argv[++i],0,1048576,&limit)) goto usage;
        } else if (!strcmp(s,"--suggest-drop") && i+1<argc) {
            if (number(argv[++i],1,1048576,&minimum)) goto usage;
        } else if (device<0 && !strcmp(s,"--cuda")) device=DEVICE_CUDA;
        else if (device<0 && !strcmp(s,"--cpu")) device=DEVICE_CPU;
        else if (device<0 && !strcmp(s,"--hip")) device=DEVICE_HIP;
        else if (!source && *s!='-') source=s;
        else goto usage;
    }
    if (!source || (input && (prompt || file))) goto usage;
    if (cap && minimum>=0) goto usage;
    if (trace.calls && (!trace.chat || cap || minimum>=0)) goto usage;
    if (phase==PHASE_DECODE && generate<1) goto usage;
    if (view!=PAIRS && view!=TRANSITIONS && view!=EXPERT_REPORT && (min_hits>=0 || sort>=0)) goto usage;
    if (minimum>=0 && (!spec || (!file && !prompt && !input) || top || drop || view || limit>=0)) goto usage;
    Layout model={0};
    if (layout(&model,source)) {
        fprintf(stderr,"No supported routed experts in %s\n",source);
        return 1;
    }
    if (trace.chat && !model.snapshot) {
        fprintf(stderr,"Chat routing probes require a Qwen4 snapshot\n");
        return 1;
    }
    int width=0;
    for (int l=0;l<LAYERS;l++) if ((layer<0 || l==layer) && model.width[l]>width) width=model.width[l];
    if (!width || expert>=width) {
        fprintf(stderr,"No such routed layer or expert\n"); return 1;
    }
    if (policy(&model,drop,top)) return 1;
    if (!model.snapshot && mass>=0) goto usage;
    trace.generate=generate<0 ? 0 : generate;
    trace.phase=phase<0 ? PHASE_ALL : phase;
    trace.mass=mass>=0 ? mass : trace.generate ? model.cfg.expert_mass : 0;
    if (expert_policy.top) model.k=expert_policy.top;
    if (cap || trace.calls) {
        trace.capability=capability_name(trace.calls ? CAP_TOOLS : cap);
        if (!view && !sample) {
            view=USAGE;
            trace.brief=1;
        }
    }
    if (!cap && !input && !prompt && !file && (sample || view || expert>=0 || spec || top || drop ||
                                      trace.generate || phase>=0 || mass>=0))
        prompt="Hello world. 你好世界。 Привет мир. नमस्ते दुनिया। বাংলা ভাষা। தமிழ் மொழி. 日本語です。 def add(a, b): return a + b";
    if (!cap && !input && !prompt && !file) return report(&model,layer,expert,0,0);
    char *text=file ? corpus(file) : NULL;
    if (file) prompt=text;
    Vocabulary v={0};
    trace.width=model.width;
    trace.k=model.k;
    trace.vocab=&v;
    expert_probe=observe;
    int disabled=model.cfg.drop_caps & ~(1<<CAP_MTP);
    int bad=(file && !text) || (prompt && !*prompt) || vocabulary_load(&v,source) || vocabulary_select(&v,spec) ||
        (disabled && trace.generate && vocabulary_filter_caps(source,NULL,1,disabled)) ||
        probe(&model,prompt,input,device) || expert_window(&trace);
    if (!bad && trace.capability) capability_window(cap);
    if (limit<0) limit=cli_json || view==TIMELINE ? 0 : view==VOCABULARY ? 6 : trace.brief ? 8 : 10;
    ExpertFilter filter={layer,expert,limit,min_hits<0 ? 1 : min_hits,sort<0 ? BY_HITS : sort};
    if (!bad) {
        if (view) bad=expert_render(&trace,&filter,view);
        else if (minimum>0) bad=suggest(&model,layer,expert,minimum);
        else bad=report(&model,layer,expert,limit,1);
    }
    expert_probe=NULL;
    free(trace.routes);
    free(text);
    vocabulary_free(&v);
    if (bad) fprintf(stderr,"Cannot collect expert routes. Check the device, tokenizer and prompt length.\n");
    return bad;
usage:
    return cli_usage("inspect");
}
