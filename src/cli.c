#include "cli.h"
#include "output.h"
#include "timing.h"
#include "vocabulary.h"
#include "capabilities.h"
#include "experts.h"
#include "config.h"
#include "environment.h"
#include "router.h"
#include "pull.h"
#include "models/gguf.h"
#include "models/diffusion.h"
#include "models/g4profile.h"
#include "models/inkling.h"
#include "models/qwen3.h"
#include "models/qwen4.h"
#include "train/tune.h"
#include "train/chat.h"
#include "train/qwen3.h"
#include "train/q3tune.h"
#include "train/ftune.h"
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>

int cli_context(const char *s) {
    if (!s) return 0;
    size_t n=strspn(s,"0123456789");
    if (!n || n>7) return 0;
    int scale=1;
    if (s[n]) {
        if ((s[n]!='k' && s[n]!='K') || s[n+1]) return 0;
        scale=1024;
    }
    int tokens=atoi(s);
    return tokens<=Q_MAX_CONTEXT/scale ? tokens*scale : 0;
}

int cli_catalog(char *binary,const char *path,int port,int check) {
    char listen[16];
    char *args[7]={binary,"router","--supervise",(char *)path};
    int n=4;
    if (check) args[n++]="--check";
    if (port) {
        snprintf(listen,sizeof(listen),"%d",port);
        args[n++]="-p";
        args[n++]=listen;
    }
    return router_command(n,args);
}

// Inspection and export pass identical selections to the shard planner.
// The inspection mode has no destination and cannot publish a checkpoint.
static int qwen_prune(int argc,char **argv,int preview) {
    char *drop=NULL,*caps=NULL,*source=NULL,disabled[128]={0};
    int end=preview ? argc : argc-1,plan=0;
    for (int i=2;i<end;i++) {
        char *a=argv[i];
        if (preview && !strcmp(a,"--prune-plan") && !plan) plan=1;
        else if (!strcmp(a,"--drop-experts") && !drop && i+1<end) drop=argv[++i];
        else if (!strcmp(a,"--drop-caps") && !caps && i+1<end) caps=argv[++i];
        else if (*a!='-' && !source) source=a;
        else return cli_usage(argv[1]);
    }
    if (!source || (!drop && !caps) || preview!=plan) return cli_usage(argv[1]);
    if (caps) {
        Config cfg={0};
        if (read_config(source,&cfg) || !cfg.snapshot) return cli_usage(argv[1]);
        int bits=capability_drops(caps,cfg.drop_caps);
        if (!bits) return cli_usage(argv[1]);
        for (int i=1;i<CAP_COUNT;i++) if (bits & (1<<i)) {
            size_t used=strlen(disabled);
            if (snprintf(disabled+used,sizeof(disabled)-used,"%s%s",used ? "," : "",
                         capability_name(i))>=sizeof(disabled)-used) return 1;
        }
    }
    if (drop && expert_configure(source,drop,NULL)) return 1;
    // Pass the same validated exclusions used by the live router.
    char mask[40*256+1];
    for (int l=0;l<40;l++) for (int e=0;e<256;e++)
        mask[l*256+e]=expert_policy.drop[l][e] ? '1' : '0';
    mask[40*256]=0;
    char *mode=preview ? (cli_json ? "json" : "plan") : "write";
    char *args[]={argv[0],source,preview ? "" : argv[argc-1],mask,disabled,mode};
    return python_tool("tools/compact-qwen4.py",6,args);
}

static int compact(int argc,char **argv) {
    if (argc>2 && (!strcmp(argv[2],"--drop-experts") || !strcmp(argv[2],"--drop-caps")))
        return qwen_prune(argc,argv,0);
    const char *replay=NULL;
    if (argc>=8 && !strcmp(argv[argc-2],"--distill")) {
        replay=argv[argc-1];
        argc-=2;
    }
    if ((argc!=6 && argc!=7) || (argc==7 && strcmp(argv[6],"channels") && strcmp(argv[6],"blocks")))
        return cli_usage("compact");
    char *end,cache[1024];
    long width=strtol(argv[5],&end,10);
    if (*end || width<=0 || width>=G4_FF || width%256) {
        fprintf(stderr,"Use a positive multiple of 256 below %d for WIDTH\n",G4_FF);
        return 1;
    }
    const char *path=model_path(argv[2],cache);
    return !path || g4_compact(path,argv[3],argv[4],width,argc==7 && !strcmp(argv[6],"blocks"),replay);
}

static int quantize(int argc,char **argv) {
    if (argc!=4 && argc!=5) return cli_usage("quantize");
    char cache[1024];
    const char *path=model_path(argv[2],cache);
    return !path || gguf_quantize(path,!strcmp(argv[3],"--dry-run") ? NULL : argv[3],
                                  argc==5 ? argv[4] : "q4_k");
}

static int inspect(int argc,char **argv) {
    if (argc==4 && !strcmp(argv[2],"qwen3")) return q3_inspect(argv[3]);
    if (argc>3 && (!strcmp(argv[3],"--keep") || !strcmp(argv[3],"--replay")))
        return g4_activity(argc,argv);
    struct stat st;
    if (argc==3 && !stat(argv[2],&st) && st.st_size==sizeof(G4Profile)) {
        FILE *f=fopen(argv[2],"rb");
        char magic[8];
        if (f) {
            int stats=fread(magic,1,8,f)==8 && !memcmp(magic,"CF4STAT1",8);
            fclose(f);
            if (stats) return g4_activity(argc,argv);
        }
    }
    return argc<3 ? cli_usage("inspect") : inference(argc,argv);
}

static int prepare(int argc,char **argv) {
    if (argc>=4 && !strcmp(argv[2],"stories")) {
        if (argc==4) return prepare_stories(argv[3],NULL);
        if (argc==6 && !strcmp(argv[4],"--profile")) return prepare_stories(argv[3],argv[5]);
        return cli_usage("prepare");
    }
    return prepare_qwen3(argc,argv);
}

static int evaluate(int argc,char **argv) {
    return argc>=3 && !strcmp(argv[2],"flash") ? flash_tune(argc,argv,0) : q3_eval(argc,argv);
}

static int train(int argc,char **argv) {
    if (argc>=3 && !strcmp(argv[2],"diffusion-adapter")) return python_tool("tools/block_train.py",argc,argv);
    if (argc>=3 && !strcmp(argv[2],"flash")) return flash_tune(argc,argv,1);
    return argc>=3 && !strcmp(argv[2],"qwen3") ? q3_tune(argc,argv) : tune(argc,argv);
}

typedef struct {
    const char *name,*summary,*usage;
    int (*run)(int,char **);
} Command;

int overtone_features(int argc,char **argv);

static int diffusion_backend(int argc,char **argv) {
    if (argc>2 && !strcmp(argv[2],"overtone-features")) return overtone_features(argc,argv);
    if (argc>2 && (!strcmp(argv[2],"clover") || !strcmp(argv[2],"hybrid")))
        return python_tool("tools/block_cli.py",argc,argv);
    if (argc>2 && (!strcmp(argv[2],"gemma") || !strcmp(argv[2],"nemotron")))
        return python_tool("tools/diffusion_backends.py",argc,argv);
    if (argc>2 && !strcmp(argv[2],"train")) {
        for (int i=3;i<argc && strcmp(argv[i],"--");i++)
            if (!strcmp(argv[i],"--cuda")) return python_tool("tools/diffusion_train.py",argc,argv);
    }
    return diffusion_command(argc,argv);
}

static int diffusion_cli(int argc,char **argv) {
    if (argc>2 && !strcmp(argv[2],"serve") && cli_json) return cli_usage("diffusion");
    const char *ext=argc>3 ? strrchr(argv[3],'.') : NULL;
    if (argc<5 || strcmp(argv[2],"train") || !ext || strcmp(ext,".toml"))
        return diffusion_backend(argc,argv);
    DiffProfile p;
    if (read_diffusion_profile(argv[3],&p)) return 1;
    char **args=calloc(argc+15,sizeof(*args));
    if (!args) return 1;
    memcpy(args,argv,3*sizeof(*args));
    args[3]=argv[4]; args[4]=p.output;
    int n=5;
    for (int i=0;i<p.count;i++) { args[n++]=p.flags[i]; args[n++]=p.values[i]; }
    for (int i=5;i<argc;i++) args[n++]=argv[i];
    int result=diffusion_backend(n,args);
    free(args);
    return result;
}

static const Command commands[]={
    {"diffusion","Train and run masked or block diffusion models","diffusion run MODEL PROMPT [-n N] [--steps N] [--block-size N] [--raw]\n"
        "  cfllm diffusion chat MODEL [MESSAGE] [--system TEXT] [-n N] [--steps N]\n"
        "  cfllm diffusion infill MODEL 'left <mask> right' [-n N]\n"
        "  cfllm diffusion serve MODEL [-p PORT] [-n N] [--steps N]\n"
        "  cfllm diffusion train TEXT NEW.safetensors [-n N] [--dim N] [--layers N]\n"
        "      [--batch N] [--lr F] [--steps N] [--eval TEXT] [--seed N]\n"
        "      [--cuda for BF16 pretraining with PyTorch and safetensors]\n"
        "  cfllm train diffusion etc/diffusion-10m.toml TEXT [--cuda] [--steps N]\n"
        "  cfllm diffusion tune MODEL CHAT.jsonl NEW.adapter [--epochs N]\n"
        "  cfllm diffusion eval MODEL CHAT.jsonl [--adapter FILE]\n"
        "  cfllm train diffusion-adapter qwen4 DATA.jsonl NEW.safetensors [--cuda] [--tensor-cores]\n"
        "  cfllm train diffusion-adapter qwen3.5-base:0.8b DATA.jsonl NEW.safetensors [--steps N]\n"
        "  cfllm diffusion hybrid DIR PROMPT --adapter FILE [--cpu|--cuda]\n"
        "  cfllm diffusion clover DIR PROMPT [--strategy block|spec|ar] [--block-size N]\n"
        "  cfllm diffusion gemma DIR PROMPT [-n N] [--steps N] [--entropy F] [--cpu|--cuda]\n"
        "  cfllm diffusion nemotron DIR PROMPT [--strategy spec|block|ar] [--block-size N]\n"
        "  MODEL can be mdlm:11m, a character SafeTensors file, qwen3-diffusion:0.6b (Q4),\n"
        "  qwen3-mdlm:0.6b or qwen3-bd3lm:0.6b (BF16), or an A2D directory\n"
        "  (use --mode mdlm|block for directories). Qwen3 accepts --auto, --cuda or --cuda-compact.\n"
        "  For a matched causal baseline use run DIR --mode ar with Qwen3-0.6B.\n"
        "  Generation supports --threshold F, --temperature F, --seed N, --adapter FILE.\n"
        "  Use --repeat N to time multiple runs and --threads N for CPU.",diffusion_cli},
    {"chat","Chat with a local model","[options] chat MODEL [MESSAGE]\n"
        "  cfllm [options] chat qwen3 MODEL_DIR [MESSAGE]\n"
        "  cfllm chat clover:35b [MESSAGE] [--threshold F] [--steps N]\n"
        "  cfllm chat qwen3-bd3lm:0.6b [--steps N] [MESSAGE]\n"
        "  cfllm chat --system 'Keep replies short.' sophon:4b\n"
        "  Each line starts a turn. Use /clear, /system TEXT, /help or /bye.\n"
        "  Use -n to limit each reply and -q to hide timings.\n"
        "  Add --json --timings for token counts, cache hits and draft statistics per turn.\n"
        "  The model supplies the message template. Set system under [chat] in a profile.",inference},
    {"run","Generate text","[options] run MODEL PROMPT\n"
        "  cfllm [options] run MODEL (--chat FILE | --chat-stream FILE)\n"
        "  cfllm run qwen3 MODEL_DIR [options] [--threads N] [--learn-from FILE] [--raw] PROMPT\n"
        "  cfllm run qwen3-diffusion:0.6b [--cuda-pack] [--steps N] PROMPT\n"
        "  For Qwen3 and Gemma 4, use - for chat input from stdin.",inference},
    {"serve","Start one local inference server","serve PROFILE|SHORTCUT [options]\n"
        "  cfllm serve gemma4:31b -p 8181\n"
        "  Shortcuts include qwen4, qwen3-8b, inkling, stories260K and gpt-oss:20b.\n"
        "  Uses Python 3.11+ to resolve shortcuts. See cfllm help options.",router_command},
    {"router","Route requests across local and remote models","router [--supervise] [--check] [-p PORT] CONFIG.toml\n"
        "  cfllm router --supervise etc/router.toml\n"
        "  cfllm etc/router.toml   Start the same supervised router\n"
        "  cfllm router --dataset status|approve CONFIG.toml\n"
        "  See etc/router-requests.toml to learn from similar requests.\n"
        "  Attach to existing servers by default. --supervise manages local processes.\n"
        "  Use --check for offline validation. Requires Python 3.11+.",router_command},
    {"search","Search recommended Hugging Face GGUFs","search [QUERY ...] [--json]\n"
        "  Filter the bundled catalog by shortcut, repository or file name offline.\n"
        "  Examples: cfllm search ggml-org, cfllm search qwen Q4_K_M.",list_models},
    {"list","Show installed models","list [--local|--available|--all] [--paths] [--json] [PATH ...]\n"
        "  Scan the cache, profiles and local model directories offline.\n"
        "  --local hides incomplete files. --all includes available downloads.\n"
        "  --paths shows full weight paths instead of profiles or shortcuts.\n"
        "  Add files or directories to search. Use pull --list for download URLs.",list_models},
    {"pull","Download a model or list shortcuts","pull --list\n"
        "  cfllm pull URL|SHORTCUT [--sha256 HEX]\n"
        "  cfllm pull overtone|clover:35b|qwen3.5-base:0.8b\n"
        "  cfllm pull OWNER/REPO[@REV] FILE [--sha256 HEX]\n"
        "  cfllm pull inkling:sq15 [PACK] [--tokenizer] [--verify] [--draft] [--check]\n"
        "  SQ15 downloads the pack and tokenizer. Supply PACK to reuse a local file.\n"
        "  --tokenizer and --draft require a pack. --check validates files offline.\n"
        "  Add --verify for the complete pack digest.",pull_model},
    {"inspect","Show model, tokenizer or activity statistics","inspect MODEL\n"
        "  cfllm inspect --prune-plan QWEN4.toml [--drop-caps LIST] [--drop-experts LIST|@FILE]\n"
        "  cfllm inspect --caps MODEL [--mmproj FILE]   Capability markers and dedicated tensors\n"
        "  cfllm inspect --cap NAME MODEL   List matching controls, e.g. tools, voice, image\n"
        "  cfllm inspect --special MODEL   List special token IDs, types and spellings\n"
        "  cfllm inspect --languages MODEL   Summarize nonempty groups with examples\n"
        "  cfllm inspect --vocab [SPEC] MODEL [--limit N]   List tokens and protected IDs\n"
        "  SPEC combines IDs, ranges and scripts, e.g. 0-127,latin,han or all,!cyrillic\n"
        "  cfllm inspect --experts MODEL   Show routed expert IDs per layer\n"
        "  cfllm inspect --experts --cap tools MODEL   Route special markers or filter --ids by capability\n"
        "  cfllm inspect --experts MODEL --chat FILE [--tool-calls]   Qwen4 conversation or call spans\n"
        "  cfllm -j inspect --expert-report MODEL --prompt TEXT -n 16   All four views in one pass\n"
        "  cfllm inspect --expert-trace MODEL --prompt TEXT   Ranked routes by position\n"
        "  cfllm inspect --expert-usage MODEL --file PATH    Active, unseen and disabled experts\n"
        "  cfllm inspect --expert-pairs MODEL --file PATH    Experts routed together\n"
        "  cfllm inspect --expert-transitions MODEL --file PATH   Next routed layer per token\n"
        "  Filter pairs with --min-hits N and rank by --sort hits|jaccard|lift.\n"
        "  Add --generate N or -n N for greedy decoding, --phase all|prompt|decode to filter.\n"
        "  cfllm inspect --experts MODEL --prompt TEXT [--layer N] [--expert N] [--limit N]\n"
        "  Use --expert-vocab for a multilingual sample or --file PATH for a corpus.\n"
        "  cfllm inspect --experts MODEL --ids 32-35,42   Probe exact IDs including controls\n"
        "  cfllm inspect --experts MODEL --file PATH --vocab SPEC --suggest-drop MIN_HITS\n"
        "  cfllm inspect qwen3 MODEL_DIR\n"
        "  cfllm inspect PROFILE.stats [--keep FRACTION] [--replay FILE]",inspect},
    {"bench","Benchmark a model or local server","bench [options] MODEL [PROMPT]\n"
        "  cfllm bench -p PORT [-j CLIENTS] [MODEL [PROMPT]]\n"
        "  -n N  --repeat N  --warmup\n"
        "  Local runs accept generation options, --compare-draft and --require-draft.\n"
        "  For servers use --raw, --cases FILE.jsonl or repeat -p PORT to compare.\n"
        "  Writes JSON Lines. Defaults to 48 tokens, one round and one client.",benchmark},
    {"inkling","Run or serve native SQ15","inkling [options] MODEL PROMPT\n"
        "  cfllm inkling [options] --port PORT MODEL\n"
        "  --auto | --hip | --cuda | --cpu   --raw   --threads N   -n N   --context N   --tokenizer DIR",ink_main},
    {"quantize","Convert GGUF weights","quantize MODEL NEW.gguf|--dry-run [q4_k|q6_k]",quantize},
    {"compact","Reduce Gemma width or prune Qwen4 weights","compact GEMMA PROFILE NEW.gguf WIDTH [channels|blocks] [--distill REPLAY]\n"
        "  cfllm compact --drop-experts LIST|@FILE QWEN4.toml NEW_DIR   (Python 3.11+)\n"
        "  cfllm compact --drop-caps LIST [--drop-experts LIST|@FILE] QWEN4.toml NEW_DIR\n"
        "  Choose tools,image,video,vision,audio,voice,mtp. Shared vision needs both image and video.",compact},
    {"tune","Train an adapter","tune PROFILE TRAIN.jsonl NEW_ADAPTER [options]\n"
        "  cfllm tune qwen3 MODEL_DIR TRAIN.jsonl NEW_ADAPTER [options]\n"
        "  cfllm tune flash GGUF|SHORTCUT TRAIN.jsonl NEW_ADAPTER [--cpu|--cuda] [--threads N]\n"
        "  --epochs N  --eval FILE  --resume FILE\n"
        "  Qwen3 adds --threads N, --lora head|qv and --cuda [--tensor-cores].\n"
        "  Q/V accepts --layers N  --rank N  --alpha F  --lr F  --accum N\n"
        "  --prefix-cache FILE reuses frozen Q/V inputs between runs.",train},
    {"eval","Evaluate an adapter","eval qwen3 MODEL_DIR DATA.jsonl [--adapter FILE] [--threads N] [--cuda [--tensor-cores]]\n"
        "  cfllm eval flash GGUF|SHORTCUT DATA.jsonl [--adapter FILE] [--threads N] [--cpu|--cuda]",evaluate},
    {"distill","Collect private teacher replies","distill MODEL PROMPTS.jsonl NEW.jsonl [-p PORT] [-n COUNT] [--teacher-system FILE]\n"
        "  Append FILE to the teacher system message only. Review answers for copied context.\n"
        "  Local teacher defaults to port 8181 and 256 tokens.",distill_chat},
    {"prepare","Check or tokenize training data","prepare stories INPUT.jsonl [--profile PROFILE]\n"
        "  cfllm prepare qwen3 TOKENIZER_DIR INPUT.jsonl [--tokens|--prompt]",prepare},
    {"split","Split training and validation rows","split INPUT.jsonl NEW_TRAIN NEW_DEV [--percent N] [--seed N]",split_training},
    {"merge","Merge training rows","merge INPUT.jsonl ...",merge_training},
    {NULL}
};

static const Command *command(const char *name) {
    for (const Command *c=commands;c->name;c++) if (!strcmp(c->name,name)) return c;
    return NULL;
}

int cli_usage(const char *name) {
    const Command *c=command(name);
    if (c) fprintf(stderr,"Usage: cfllm %s\n",c->usage);
    return 1;
}

static void options(void) {
    puts("Options override the TOML profile. MODEL accepts a path, shortcut or GGUF URL.\n"
         "Use etc/gpu/inkling.toml for Strata. Direct SQ15 packs run natively.\n"
         "  --auto                          Pick a local device and tune inference for it\n"
         "                                  Explicit generation flags take precedence\n"
         "  --cpu  --cuda  --hip  --metal   Select a local device\n"
         "  --mlx                           Qwen4 GGUF on MLX Metal (make mlx)\n"
         "  --hybrid                        Serve Stories on CPU and CUDA with 2+ workers\n"
         "  -j  --json                      JSON output (use -j N for workers or clients)\n"
         "  -p PORT  -j WORKERS             Server port and workers (1 to 64, default 4)\n"
         "  --warmup  --no-warmup           Run or skip inference before listening\n"
         "  -n N  -q                        Limit output tokens and silence timing reports\n"
         "  --system TEXT                   Override [chat] system for chat or plain run\n"
         "  --adapter FILE                  Apply an output adapter\n"
         "  --drop-caps LIST                Qwen4 tools, image, video, vision, audio, voice, mtp\n"
         "  --drop-experts LIST|@FILE       Exclude [layer:]id[-id] entries (comma separated)\n"
         "  --expert-top N                  Cap routed experts per token (Qwen4 4, 6 or 8)\n"
         "  --vocab N|SPEC                  Row budget or ID/script list (see help inspect)");
    printf("  -c N  --context N               Context limit (k/K = 1024 tokens), Qwen4 up to %d (default %d)\n",Q_MAX_CONTEXT,Q_CONTEXT);
    puts("\nFlash\n"
         "  --think  --no-think             Toggle thinking where supported (default off)\n"
         "  --image FILE --mmproj FILE      Image and GLM-4.6V F16 projector (CUDA)\n"
         "  --memory-bytes N                Estimated memory limit (default 32000000000)\n"
         "\nGPT-OSS\n"
         "  --effort LEVEL                  low, medium, high, none or off\n"
         "  --max-reasoning-tokens N        Limit reasoning before answering (0 skips it)\n"
         "\nLearning with Gemma 4, Qwen3 NVFP4 and local servers\n"
         "  --learn  --no-learn             Enable in-memory drafts or disable learning\n"
         "                                 Also on Flash, GPT-OSS GPU and Qwen4 CUDA servers\n"
         "                                 Qwen4 requires MTP and DFlash2 off\n"
         "  --learn-from FILE               Seed verified drafts from reviewed chat JSONL\n"
         "                                  Gemma 4, Qwen3 and Qwen4 accept tool calls\n"
         "                                  Flash and GPT-OSS servers accept text only\n"
         "  --learn=FILE                    Gemma, save private prompt and reply IDs\n"
         "\nGemma 4, Qwen3 NVFP4 and Qwen4\n"
         "  --mtp  --no-mtp                 Toggle Qwen4 MTP or the Gemma assistant\n"
         "  --tensor-cores  --no-tensor-cores  Toggle lower-precision CUDA projections\n"
         "\nQwen4\n"
         "  --dflash  --no-dflash           Toggle DFlash2 instead of MTP\n"
         "  --diffusion overtone|DIR        Use full Qwen4 CUDA with block drafts (4 or 8)\n"
         "  --block-size 4|8                OVERTONE block width including the anchor\n"
         "  --draft-vocab N                 Limit DFlash2 or OVERTONE proposal rows (minimum 4096)\n"
         "  --expert-mass P                 Keep 50 to 99% of top-eight mass (approximate)\n"
         "  --no-expert-mass                Use all eight experts");
}

static void command_help(const Command *c) {
    printf("cfllm %s\n",c->usage);
    if (c->run==inspect) vocabulary_help();
}

int cli_help(const char *topic) {
    if (!topic) {
        puts("Usage: cfllm [options] [COMMAND ... | config.toml | model.gguf]   See cfllm help COMMAND, options, env or all.");
        for (const Command *c=commands;c->name;c++) {
            printf("  %-10s %s",c->name,c->summary);
            // Pair related commands so the index fits a 24-line terminal.
            if (!strcmp(c->name,"search") || !strcmp(c->name,"tune") || !strcmp(c->name,"split")) {
                c++;
                printf("    %-10s %s",c->name,c->summary);
            }
            putchar('\n');
        }
        puts("  -p PORT -j N -n N -c N -q --json --system TEXT --learn[=FILE] --auto --cpu --cuda --hip --metal");
        environment(1);
        return 0;
    }
    int all=!strcmp(topic,"all");
    const Command *c=command(topic);
    if (all) {
        cli_help(NULL);
        for (c=commands;c->name;c++) {
            putchar('\n');
            command_help(c);
        }
    } else if (c) {
        command_help(c);
        if (c->run==inference) puts("See cfllm help options for generation flags.");
        return 0;
    }
    if (all || !strcmp(topic,"options")) options();
    else if (strcmp(topic,"env")) {
        fprintf(stderr,"Unknown help topic %s\n",topic);
        return 1;
    }
    if (all || !strcmp(topic,"env")) environment(0);
    return 0;
}

static int dispatch(int argc,char **argv) {
    if (argc>1) {
        if (!strcmp(argv[1],"help")) return argc>3 ? 1 : cli_help(argc==3 ? argv[2] : NULL);
        const Command *c=command(argv[1]);
        if (c) {
            if (argc==3 && (!strcmp(argv[2],"--help") || !strcmp(argv[2],"-h"))) return cli_help(c->name);
            return c->run(argc,argv);
        }
    }
    return inference(argc,argv);
}

static int json_flag(const char *s) {
    return !strcmp(s,"-j") || !strcmp(s,"--json");
}

static int json_inspect(int argc,char **argv) {
    char cache[1024];
    Config cfg={0};
    const char *path=model_path(argv[2],cache);
    if (!path) return 1;
    const char *ext=strrchr(path,'.');
    if (ext && !strcmp(ext,".toml")) {
        if (read_config(path,&cfg)) return 1;
        if (!cfg.snapshot && *cfg.weights) path=model_path(cfg.weights,cache);
        if (!path) return 1;
    }
    if (!gguf_magic(path)) return json_text(argc,argv,dispatch);
    GgufInfo info;
    if (gguf_probe(path,&info,0)) return 1;
    fputs("{\"architecture\":",stdout);
    quote_output(stdout,info.arch,strlen(info.arch));
    printf(",\"format\":\"GGUF\",\"version\":%u,\"tensors\":%ld,\"metadata\":%ld,\"vocab\":%ld}\n",
           info.version,info.tensors,info.keys,info.vocab);
    return 0;
}

int main(int argc,char **argv) {
    // These parsers expect their subcommand first. Keep a leading --auto
    // usable here as it is for run and chat, without scanning prompt text.
    if (argc>2 && !strcmp(argv[1],"--auto") &&
        (!strcmp(argv[2],"bench") || !strcmp(argv[2],"inkling") || !strcmp(argv[2],"serve"))) {
        int at=!strcmp(argv[2],"serve") && argc>3 && argv[3][0]!='-' ? 3 : 2;
        char *flag=argv[1];
        memmove(argv+1,argv+2,(at-1)*sizeof(*argv));
        argv[at]=flag;
    }
    // Only scan options, never reinterpret a literal run prompt or the
    // value of --system as an output flag. Numeric -j keeps its old meaning.
    int cmd=0,timings=0,first_arg=0;
    for (int i=1;i<argc;i++) {
        const char *s=argv[i];
        if (!strcmp(s,"--timings")) {
            timings++;
            memmove(argv+i,argv+i+1,(argc-i)*sizeof(*argv));
            argc--; i--;
        } else if (json_flag(s)) {
            if (!strcmp(s,"-j") && (!cmd || strcmp(argv[cmd],"inspect")) &&
                i+1<argc && argv[i+1][0]>='0' && argv[i+1][0]<='9') { i++; continue; }
            if (cli_json) { fprintf(stderr,"Specify -j or --json once\n"); return 1; }
            cli_json=1;
            memmove(argv+i,argv+i+1,(argc-i)*sizeof(*argv));
            argc--; i--;
        } else if (!cmd && (command(s) || !strcmp(s,"help"))) cmd=i;
        else if (cmd==1 && !strcmp(argv[1],"inspect") && !strcmp(s,"--vocab")) continue;
        else if (!strcmp(s,"-n") || !strcmp(s,"-p") || !strcmp(s,"-c") || !strcmp(s,"--context") ||
                 !strcmp(s,"--diffusion") || !strcmp(s,"--steps") || !strcmp(s,"--block-size") || !strcmp(s,"--mode") ||
                 !strcmp(s,"--temperature") || !strcmp(s,"--threshold") || !strcmp(s,"--seed") ||
                 !strcmp(s,"--system") || !strcmp(s,"--adapter") || !strcmp(s,"--vocab") ||
                 !strcmp(s,"--draft-vocab") || !strcmp(s,"--expert-mass") || !strcmp(s,"--threads") ||
                 !strcmp(s,"--effort") || !strcmp(s,"--learn-from") || !strcmp(s,"--max-reasoning-tokens") ||
                 !strcmp(s,"--expert-top") || !strcmp(s,"--drop-experts") || !strcmp(s,"--drop-caps") ||
                 !strcmp(s,"--prompt") || !strcmp(s,"--file") || !strcmp(s,"--chat") || !strcmp(s,"--image") || !strcmp(s,"--mmproj") || !strcmp(s,"--memory-bytes")) i++;
        else if (cmd && (!strcmp(argv[cmd],"inspect") || !strcmp(argv[cmd],"list") || !strcmp(argv[cmd],"search"))) continue;
        else if (*s!='-') { first_arg=i; break; }
        else if (cmd && strcmp(argv[cmd],"run") && strcmp(argv[cmd],"chat")) break;
    }
    int chat=cmd && (!strcmp(argv[cmd],"chat") || (!strcmp(argv[cmd],"diffusion") &&
        cmd+1<argc && !strcmp(argv[cmd+1],"chat")));
    if (timings) {
        if (timings>1 || !cli_json || !chat) {
            fprintf(stderr,"Use --timings once with chat --json\n");
            return 1;
        }
        // The Metal plugin registers the accumulator while loading.
        static BenchStats turns;
        bench_stats=&turns;
    }
    if (cmd==1 && !strcmp(argv[1],"inspect")) {
        for (int i=2;i<argc;i++) if (!strcmp(argv[i],"--experts") || !strcmp(argv[i],"--expert") ||
                                   !strncmp(argv[i],"--expert-",9))
            return inspect_experts(argc,argv);
        for (int i=2;i<argc;i++) if (!strcmp(argv[i],"--prune-plan"))
            return qwen_prune(argc,argv,1);
        for (int i=2;i<argc;i++)
            if (!strcmp(argv[i],"--caps") || !strcmp(argv[i],"--capabilities") || !strcmp(argv[i],"--cap"))
                return inspect_capabilities(argc,argv);
        for (int i=2;i<argc;i++)
            if (!strcmp(argv[i],"--special") || !strcmp(argv[i],"--special-tokens") ||
                !strcmp(argv[i],"--vocab") || !strcmp(argv[i],"--tokens") ||
                !strcmp(argv[i],"--languages") || !strcmp(argv[i],"--groups"))
                return inspect_vocab(argc,argv);
    }
    // Route explicit diffusion verbs and pinned shortcuts before causal
    // parsing. Only inspect the model slot, never the text of the prompt.
    if (argc>2 && !strcmp(argv[1],"train") && !strcmp(argv[2],"diffusion-adapter")) return train(argc,argv);
    if (!cmd && argc>1 && (!strcmp(argv[1],"train") || !strcmp(argv[1],"infill"))) cmd=1;
    if (cmd && cmd+1<argc) {
        int at=first_arg>cmd ? first_arg : cmd+1;
        const char *verb=argv[cmd],*model=argv[at];
        if (!strcmp(model,"clover:35b") && (!strcmp(verb,"chat") || !strcmp(verb,"run"))) {
            if (cli_json) return cli_usage(verb);
            memmove(argv+2,argv+1,(cmd-1)*sizeof(*argv));
            argv[1]=(char *)verb;
            return python_tool("tools/block_cli.py",argc,argv);
        }
        int explicit=!strcmp(model,"diffusion");
        int direct=!strcmp(verb,"infill") || diffusion_mode(model);
        if ((explicit || direct) && (!strcmp(verb,"run") || !strcmp(verb,"chat") || !strcmp(verb,"serve") ||
            !strcmp(verb,"tune") || !strcmp(verb,"eval") || !strcmp(verb,"infill") ||
            (explicit && !strcmp(verb,"train")))) {
            if (cli_json && !strcmp(verb,"serve")) return cli_usage("diffusion");
            char **args=calloc(argc+2,sizeof(*args));
            if (!args) return 1;
            args[0]=argv[0]; args[1]="diffusion"; args[2]=argv[cmd];
            int n=3;
            for (int i=1;i<argc;i++) if (i!=cmd && (!explicit || i!=at)) args[n++]=argv[i];
            int result=cli_json && !chat ? json_text(n,args,dispatch) : diffusion_cli(n,args);
            free(args);
            return result;
        }
    }
    if (!cli_json) return dispatch(argc,argv);
    if (!cmd && !(argc==2 && (!strcmp(argv[1],"-h") || !strcmp(argv[1],"--help")))) {
        fprintf(stderr,"JSON output requires a command. Use -j N for server workers.\n");
        return 1;
    }
    const char *name=cmd ? argv[cmd] : "help";
    int help=cmd && cmd+1<argc && (!strcmp(argv[cmd+1],"-h") || !strcmp(argv[cmd+1],"--help"));
    if (!help && (chat || !strcmp(name,"bench") || !strcmp(name,"list") || !strcmp(name,"search"))) return dispatch(argc,argv);
    if (!help && !strcmp(name,"inspect") && argc==3) return json_inspect(argc,argv);
    return json_text(argc,argv,dispatch);
}
