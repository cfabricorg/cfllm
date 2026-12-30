// One mutable canvas per command or server worker. Never expose a mask
// or a tentative prediction. A full-context MDLM always starts at row 0.
#include "diffusion.h"
#include "qtoken.h"
#include "qwen4.h"
#include "../cli.h"
#include "../local.h"
#include "../pull.h"
#include "../timing.h"
#include <math.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const char alphabet[]="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

int diff_ascii(int byte) {
    if (byte>=32 && byte<=126) return byte-32;
    return byte=='\n' ? 95 : byte=='\t' ? 96 : byte=='\r' ? 97 : -1;
}

int diff_encode(Diffusion *d,const char *text,int *ids,int cap) {
    if (!*text) return 0;
    if (cap<1) return -1;
    if (d->tokens) return ft_continuation(d->tokens,text,ids,cap);
    if (!d->tiny) {
        int n=q_encode_draft(NULL,text,ids,cap);
        return n ? n : -1;
    }
    int n=0;
    while (*text) {
        if (n>=cap) return -1;
        if (d->vocab==65) {
            const char *p=strchr(alphabet,*text);
            if (!p) return -1;
            ids[n]=p-alphabet;
        } else if ((ids[n]=diff_ascii(*text))<0) return -1;
        n++; text++;
    }
    return n;
}

// A NULL assistant body opens the reply. Control tokens are inserted
// separately so user text cannot manufacture them through the tokenizer.
int diff_turn(Diffusion *d,const char *role,const char *body,int n) {
    if (n<0 || n>=d->context) return -1;
    if (d->tiny) {
        int k=body ? diff_encode(d,body,d->ids+n,d->context-n) : 0;
        return k<0 ? -1 : n+k;
    }
    d->ids[n++]=151644;
    int k=diff_encode(d,role,d->ids+n,d->context-n);
    if (k<0 || n+k>=d->context) return -1;
    n+=k;
    d->ids[n++]=198;
    if (!body) {
        if (n+4>d->context) return -1;
        d->ids[n++]=151667; d->ids[n++]=271;
        d->ids[n++]=151668; d->ids[n++]=271;
    } else {
        k=diff_encode(d,body,d->ids+n,d->context-n);
        if (k<0 || n+k+2>d->context) return -1;
        n+=k;
        d->ids[n++]=151645; d->ids[n++]=198;
    }
    return n;
}

// Positions are relative to the current tile. Prefill (count=0) skips
// the entire vocabulary head. Training and sampling request full scores.
static int score(Diffusion *d,int pos,int n,int count,float time,int greedy,int frozen) {
    if (d->client>=0) {
        struct pollfd ready={d->client,0,0};
        if (poll(&ready,1,0)>0 && (ready.revents&(POLLERR|POLLHUP))) return 1;
    }
    if (n<1 || n>DIFF_TILE || pos<0 || pos+n>d->context || count<0 || count>n ||
        (d->blocked && n>d->options.block) || (!d->blocked && pos)) return 1;
    for (int i=0;i<count;i++) if (d->positions[i]<0 || d->positions[i]>=n) return 1;
    if (d->tiny) {
        tiny_predict(d->tiny,d->ids,n,time,d->work);
        for (int i=0;i<count;i++)
            memcpy(d->hidden+i*d->dim,d->work+d->positions[i]*d->dim,d->dim*sizeof(float));
        diff_project(&d->model.out,d->hidden,d->logits,count);
    } else if (d->gpu) {
        if (diff_cuda_forward(d,pos,n,count,greedy,frozen)) return 1;
    } else if (diff_qwen_forward(d,pos,n,count)) return 1;
    if (d->adapter) for (int i=0;i<count;i++)
        fhead_add(d->adapter,d->hidden+i*d->dim,d->logits+i*d->vocab);
    return 0;
}

int diff_score(Diffusion *d,int pos,int n,int count,float time,int greedy) {
    return score(d,pos,n,count,time,greedy,0);
}

static int choose(Diffusion *d,int row,float temp,int stop,unsigned *rng) {
    float *scores=d->logits+row*d->vocab;
    int end=d->tiny ? d->vocab : stop ? 151646 : 151643;
    int id=0;
    float peak=scores[0];
    for (int i=0;i<end;i++) {
        if (i==151644) continue;
        if (!isfinite(scores[i])) return 1;
        if (scores[i]>peak) { peak=scores[i]; id=i; }
    }
    double mass=0;
    for (int i=0;i<end;i++) {
        if (i==151644) continue;
        scores[i]=expf((scores[i]-peak)/(temp ? temp : 1));
        mass+=scores[i];
    }
    if (temp) {
        double draw=diff_uniform(rng)*mass;
        for (int i=0;i<end;i++) if (i!=151644 && (draw-=scores[i])<0) { id=i; break; }
    }
    d->choices[row]=(DiffChoice){id,d->positions[row],scores[id]/mass};
    return 0;
}

static int confident(const void *pa,const void *pb) {
    const DiffChoice *a=pa,*b=pb;
    if (a->confidence==b->confidence) return a->position-b->position;
    return a->confidence>b->confidence ? -1 : 1;
}

static int publish(Diffusion *d,int id,DiffEmit emit,void *arg) {
    char text[2]={0};
    const char *s=text;
    if (d->tiny) text[0]=d->vocab==65 ? alphabet[id] : id<95 ? id+32 : "\n\t\r"[id-95];
    else s=d->tokens ? ft_piece(d->tokens,id) : q_piece(id);
    if (!*s) s="\xef\xbf\xbd";
    if (emit && emit(arg,s)) return 1;
    if (!d->generated) d->first=seconds();
    d->generated++;
    return 0;
}

// Matched Qwen3 baseline. Use the same tokenizer, template, storage,
// projection precision and greedy reduction as the two A2D snapshots.
static int causal_run(Diffusion *d,DiffOptions opt,int prefix,DiffEmit emit,void *arg) {
    if (!prefix) return 1;
    unsigned rng=opt.seed;
    int pos=0,greedy=d->gpu && !opt.temperature;
    while (d->generated<opt.length) {
        int n=prefix+d->generated-pos;
        if (n>opt.block) {
            if (diff_score(d,pos,opt.block,0,0,0)) return 1;
            pos+=opt.block;
            continue;
        }
        d->positions[0]=n-1;
        if (diff_score(d,pos,n,1,0,greedy) || (!greedy && choose(d,0,opt.temperature,1,&rng))) return 1;
        d->passes++;
        int id=d->choices[0].id;
        if (id==151645 || id==151643) break;
        pos+=n;
        d->ids[pos]=id;
        if (publish(d,id,emit,arg)) return 1;
    }
    return 0;
}

int diff_generate(Diffusion *d,DiffOptions opt,int prefix,int suffix,DiffEmit emit,void *arg) {
    if (prefix<0 || suffix<0 || opt.length<1 || opt.length>d->context-prefix-suffix ||
        (d->blocked && suffix) || opt.steps<1 || opt.block<1 || opt.block>DIFF_TILE ||
        (d->blocked && opt.block!=d->options.block)) return 1;
    d->generated=d->passes=0;
    d->first=0;
    if (d->causal) return causal_run(d,opt,prefix,emit,arg);
    unsigned rng=opt.seed;
    int end=prefix+opt.length,block=opt.block,visible=prefix;
    for (int i=prefix;i<end;i++) d->ids[i]=d->mask;
    // The prompt may end mid-block. Freeze that partial prefix during
    // sampling, then rebuild the boundary block when it becomes history.
    DiffHistory *h=d->history;
    if (h) {
        int i=0;
        while (i+block<=prefix && i+block<=h->valid &&
               !memcmp(h->ids+i,d->ids+i,block*sizeof(int))) i+=block;
        h->used=h->valid=i;
    }
    // On CUDA the partial prompt and first masked rows fit one tile.
    // Prompt queries must still stop at the old end of the prefix.
    int partial=d->blocked && d->gpu ? prefix%block : 0;
    if (d->blocked) for (int i=h ? h->used : 0;i<prefix-partial;i+=block) {
        int n=prefix-i<block ? prefix-i : block;
        if (diff_score(d,i,n,0,0,0)) return 1;
        if (h && n==block) h->valid=i+n;
    }
    int blocks=(opt.length+block-1)/block;
    int rounds=(opt.steps+blocks-1)/blocks;
    for (int start=prefix;start<end;) {
        int finish=start+block-(d->blocked ? start%block : 0);
        if (finish>end) finish=end;
        int steps=rounds<finish-start ? rounds : finish-start;
        for (int step=0;step<steps;step++) {
            int frozen=start==prefix && !step ? partial : 0;
            int pos=d->blocked ? start-frozen : 0;
            int n=d->blocked ? finish-pos : end+suffix;
            int left=0;
            for (int i=start;i<finish;i++) if (d->ids[i]==d->mask) d->positions[left++]=i-pos;
            if (!left) break;
            int greedy=d->gpu && !opt.temperature && !d->adapter ? (suffix ? 2 : 1) : 0;
            if (score(d,pos,n,left,1.f-(float)step/steps,greedy,frozen)) return 1;
            d->passes++;
            if (!greedy) for (int i=0;i<left;i++)
                if (choose(d,i,opt.temperature,!suffix,&rng)) return 1;
            qsort(d->choices,left,sizeof(DiffChoice),confident);
            int take=(left+steps-step-1)/(steps-step);
            while (opt.threshold && take<left && d->choices[take].confidence>=opt.threshold) take++;
            for (int i=0;i<take;i++) d->ids[pos+d->choices[i].position]=d->choices[i].id;
            while (visible<finish && d->ids[visible]!=d->mask) {
                int id=d->ids[visible++];
                if (id==151645 || id==151643) return 0;
                if (publish(d,id,emit,arg)) return 1;
            }
        }
        if (visible!=finish) return 1;
        if (d->blocked && finish<end) {
            int base=start-start%block;
            if (diff_score(d,base,finish-base,0,0,0)) return 1;
            if (h) h->valid=finish;
        }
        start=finish;
    }
    return 0;
}

static int load(Diffusion *d,const char *name,int cuda,int mode,const char *adapter) {
    char cache[1024];
    int pinned=diffusion_mode(name);
    if (pinned && mode && mode!=pinned) {
        fprintf(stderr,"Conflicting diffusion mode for %s\n",name);
        return 1;
    }
    const char *path=model_path(name,cache);
    if (pinned) {
        mode=pinned;
        if (path && strstr(cache,"/model.safetensors")) *strrchr(cache,'/')=0;
    }
    struct stat st;
    if (!path || stat(path,&st)) return 1;
    int directory=S_ISDIR(st.st_mode);
    d->causal=mode==3;
    if (d->causal && !directory) return 1;
    d->blocked=d->causal || mode==2 || (!mode && !directory && gguf_magic(path));
    if (directory && !mode) {
        fprintf(stderr,"Specify --mode mdlm or --mode block for an A2D directory\n");
        return 1;
    }
    if (cuda<0) cuda=(directory || d->blocked) && cli_cuda_major()>=8 ? 2 : 0;
    if (directory || d->blocked) {
        if (!d->options.block) d->options.block=d->blocked ? 32 : 64;
        if (diff_qwen_open(d,path,cuda)) return 1;
    } else {
        if (cuda) { fprintf(stderr,"Use --cpu for the native character model\n"); return 1; }
        if (tensor_open(&d->file,path,0) || tiny_open(d)) return 1;
        if (!d->options.block) d->options.block=DIFF_TILE;
        d->work=malloc(DIFF_TILE*d->dim*sizeof(float));
        d->model.dense.width=d->dim;
        d->model.dense.vocab=d->vocab;
        d->model.shape=&d->model.dense;
        d->model.map=d->file.data;
        d->model.size=d->file.size;
    }
    int tile=d->blocked ? d->options.block : DIFF_TILE;
    d->hidden=malloc(tile*d->dim*sizeof(float));
    d->logits=malloc(tile*d->vocab*sizeof(float));
    if (adapter && !(d->adapter=fhead_read(adapter,&d->model))) return 1;
    return !d->hidden || !d->logits || !d->work;
}

static void release(Diffusion *d) {
    diff_cuda_close(d->gpu);
    tiny_close(d->tiny);
    ft_close(d->tokens);
    if (d->file.data) tensor_close(&d->file);
    else flash_close(&d->model);
    free(d->adapter);
    free(d->work); free(d->kv); free(d->hidden); free(d->logits);
    free(d);
}

static int output(void *arg,const char *s) {
    return fputs(s,stdout)<0 || fflush(stdout);
}

static int run(Diffusion *d,const char *text,int infill,int repeat) {
    DiffOptions opt=d->options;
    const char *hole=infill ? strstr(text,"<mask>") : NULL;
    if (infill && (!hole || strstr(hole+6,"<mask>") || d->blocked)) {
        fprintf(stderr,"Infilling needs a full-context MDLM and one <mask> marker\n");
        return 1;
    }
    int prefix,suffix=0;
    if (hole) {
        char *left=strdup(text);
        if (!left) return 1;
        left[hole-text]=0;
        prefix=diff_encode(d,left,d->ids,d->context);
        free(left);
        if (prefix<0 || prefix+opt.length>d->context) return 1;
        suffix=diff_encode(d,hole+6,d->ids+prefix+opt.length,d->context-prefix-opt.length);
    } else if (opt.raw || d->tiny) prefix=diff_encode(d,text,d->ids,d->context);
    else prefix=diff_turn(d,"assistant",NULL,diff_turn(d,"user",text,0));
    if (prefix<0 || suffix<0 || prefix+suffix+opt.length>d->context) {
        fprintf(stderr,"Unsupported input or prompt plus output exceeds %d tokens\n",d->context);
        return 1;
    }
    for (int i=0;i<repeat;i++) {
        double start=seconds();
        if (diff_generate(d,opt,prefix,suffix,i ? NULL : output,NULL)) return 1;
        double elapsed=seconds()-start;
        if (!i) putchar('\n');
        if (!quiet) fprintf(stderr,"diffusion sample=%d prompt=%d generated=%d passes=%d first_ms=%.3f elapsed_ms=%.3f tokens/s=%.2f\n",
            i+1,prefix+suffix,d->generated,d->passes,d->first ? 1000*(d->first-start) : 0,
            elapsed*1000,elapsed>0 ? d->generated/elapsed : 0);
    }
    return 0;
}

int diffusion_command(int argc,char **argv) {
    if (argc<4) return cli_usage("diffusion");
    const char *verb=argv[2],*args[3],*adapter=NULL,*eval=NULL,*system=NULL;
    int train=!strcmp(verb,"train"),tune=!strcmp(verb,"tune"),test=!strcmp(verb,"eval");
    int serve=!strcmp(verb,"serve"),infill=!strcmp(verb,"infill"),generate=infill || !strcmp(verb,"run");
    int chat=!strcmp(verb,"chat"),sample=generate || serve || chat;
    int cuda=0,device=0,automatic=0,mode=0,has_steps=0,threads=0,port=8181,repeat=1,count=0,epochs=1;
    int width=64,layers=2,batch=4;
    float lr=.001f;
    DiffOptions opt={.length=32,.steps=train ? 100 : 16,.seed=42};
    for (int i=3;i<argc;i++) {
        const char *s=argv[i];
        if (!strcmp(s,"--") && i+1==argc-1 && count<3) args[count++]=argv[++i];
        else if (*s!='-' && count<3) args[count++]=s;
        else if (!strcmp(s,"--auto") && !train && !automatic) automatic=1;
        else if (!strcmp(s,"--cpu") || (!train && (!strcmp(s,"--cuda") ||
                 !strcmp(s,"--cuda-pack") || !strcmp(s,"--cuda-compact")))) {
            if (device++) return cli_usage("diffusion");
            cuda=!strcmp(s,"--cpu") ? 0 : !strcmp(s,"--cuda-compact") ? 1 : 2;
        }
        else if (!strcmp(s,"--raw") && generate) opt.raw=1;
        else if (!strcmp(s,"-q")) quiet=1;
        else if (++i>=argc) return cli_usage("diffusion");
        else if (!strcmp(s,"--mode") && !train) {
            mode=!strcmp(argv[i],"block") ? 2 : !strcmp(argv[i],"mdlm") ? 1 : !strcmp(argv[i],"ar") ? 3 : 0;
            if (!mode) return cli_usage("diffusion");
        } else if (!strcmp(s,"--adapter") && !train && !tune) adapter=argv[i];
        else if (!strcmp(s,"--system") && chat && !system) system=argv[i];
        else if (!strcmp(s,"--eval") && train) eval=argv[i];
        else {
            char *end;
            double v=strtod(argv[i],&end);
            if (*end || end==argv[i] || !isfinite(v)) return cli_usage("diffusion");
#define NUMBER(flag,allow,field,min,max) if (!strcmp(s,flag) && (allow) && v>=min && v<=(max) && v==(int)v) field=(int)v
            NUMBER("-n",sample || train,opt.length,1,train ? DIFF_TILE : DIFF_CONTEXT);
            else NUMBER("--steps",sample || train,opt.steps,1,10000000),has_steps=1;
            else NUMBER("--seed",sample || train,opt.seed,0,2147483647);
            else NUMBER("--block-size",!train,opt.block,1,DIFF_TILE);
            else NUMBER("--threads",1,threads,1,16);
            else NUMBER("--repeat",generate,repeat,1,1000);
            else NUMBER("--dim",train,width,32,384);
            else NUMBER("--layers",train,layers,1,12);
            else NUMBER("--batch",train,batch,1,256);
            else NUMBER("--epochs",tune,epochs,1,FHEAD_MAX_EPOCHS);
            else NUMBER("-p",serve,port,1,65535);
            else if (!strcmp(s,"--temperature") && sample && v>=0 && v<=2) opt.temperature=v;
            else if (!strcmp(s,"--threshold") && sample && v>0 && v<=1) opt.threshold=v;
            else if (!strcmp(s,"--lr") && train && v>=1e-8 && v<=.1) lr=v;
            else return cli_usage("diffusion");
#undef NUMBER
        }
    }
    if ((!train && !sample && !tune && !test) ||
        (chat ? count<1 || count>2 : count!=(serve ? 1 : tune ? 3 : 2)))
        return cli_usage("diffusion");
    if (mode==3 && (strcmp(verb,"run") || adapter || opt.threshold || has_steps)) return cli_usage("diffusion");
    q_threads(threads ? threads : train && width<=64 ? 1 : 8);
    if (train) {
        if (width!=32 && width%64) return cli_usage("diffusion");
        return tiny_train(args[0],args[1],width,layers,opt.length,opt.steps,batch,opt.seed,lr,eval);
    }
    Diffusion *d=calloc(1,sizeof(*d));
    if (!d) return 1;
    d->options=opt;
    d->client=-1;
    double start=seconds();
    int bad=load(d,args[0],(automatic || chat) && !device ? -1 : cuda,mode,adapter);
    if (bad) fprintf(stderr,"Cannot load diffusion model %s or adapter\n",args[0]);
    else {
        if (!quiet) fprintf(stderr,"%s %s block=%d device_bytes=%ld load_ms=%.3f\n",
            d->causal ? "AR" : d->blocked ? "BD3LM" : "MDLM",
            !d->gpu ? "CPU" : cuda==1 ? "CUDA-compact" : "CUDA-packed",
            d->options.block,d->device_bytes,1000*(seconds()-start));
        if (serve) bad=diff_listen(d,port);
        else if (chat) {
            DiffHistory history={0};
            if (d->blocked && !d->causal && !getenv("CFLLM_NO_DIFF_CACHE")) d->history=&history;
            Console session={.interactive=1,.model=LOCAL_DIFFUSION,.diffusion=d,
                .initial=count==2 ? args[1] : NULL,.system=system,.limit=opt.length};
            bad=console_chat(&session);
            d->history=NULL;
        } else if (tune || test) bad=diff_tune(d,args[1],tune ? args[2] : NULL,epochs);
        else bad=run(d,args[1],infill,repeat);
    }
    release(d);
    return bad;
}
