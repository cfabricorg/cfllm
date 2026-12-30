// Download a single data file. No shell, repository checkout or model code.
#include "cli.h"
#include "pull.h"
#include "diffusion-pins.h"
#include "models/gguf.h"
#include "models/inkling.h"
#include "digest.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define ASSISTANT_URL "https://huggingface.co/google/gemma-4-31B-it-assistant/resolve/" \
    "627c5ec1458b9086b841a91e0512fd31fd2fbbf1/model.safetensors"
#define GEMMA_URL "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/" \
    "c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-Q4_K_M.gguf"
#define GEMMA_SHA "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84"

#define INK_URL "https://huggingface.co/SC117/Inkling-2-Mini-abliterated-Strata/resolve/" \
    "06fd00259d5bd1cd6a4e6c233b3a62452d741116/"
#define INK_SHA "b52a4827f9fef6a1bb2fc58bf55a2eff376646a6382447020ed54bf0d047925d"
static const struct { const char *name,*sha; } tokenizer[]={
    {"chat_template.jinja","53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"},
    {"merges.txt","31adaca150ddf0854db8921fca2f55294a28fa149a12eb7cd763a878acda08a7"},
    {"token_type.json","40bc8fac625623eab04a1645833e3f2f3aab0adeb581e8793e2350ca53922c3a"},
    {"tokenizer.json","6dc20cc00088745b809be45a0b002150ccdb67de68d55bb47c21f7bc214815c5"},
    {"vocab.json","e31303ccaacbe11b82275695f26c25515505210a379193a6336a760cf91888f6"},
};
#define DRAFT_URL "https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2/resolve/" \
    "04ecd36faef74e696f0a7b6b3c119264442a6234/Inkling-2-Mini-DFlash2-mix.safetensors"
#define DRAFT_SHA "cf7dbb08560dfd99544af0cdbab2915406fc571f516b19aff0fe113b9458d387"

#define SHAKESPEARE_URL "https://huggingface.co/ashishk1331/MDLM-TinyShakespeare/resolve/c094914df5acdca1a4de8315e88b193affc0107e/model.safetensors"
#define MDLM_URL "https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1/resolve/c8d24a3f4adaeef46881b450e1bf7d1005203bd7/"
#define BLOCK_URL "https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1/resolve/60f77bba67ba94231c16f5fb29bc66c500b038f1/"
static const ModelPin pins[]={
    // Keep the same URL cache keys as explicit OWNER/REPO FILE pulls.
    {"gpt-oss:20b","https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf",
     "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",12109566624L},
    {"stories260K","https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf",
     "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d",1185376L},
    {"qwen3-mdlm:0.6b",MDLM_URL "model.safetensors",
     "3485d18016ce6c302e8973809b47aa6369d6612ef9978d0690b4575d1193e932",1503300328L},
    {"qwen3-bd3lm:0.6b",BLOCK_URL "model.safetensors",
     "42c1388b9953fd6da4b2c7eef89283c24b084b6331d6a76b4447ee839525bb31",1503300328L},
    {"mdlm:11m",SHAKESPEARE_URL,
     "4fcf400e82b1fcb1765102fdce1d9dd7dd77b33ede37aa9d6885a470a601b467",45596464L},
    {"qwen3-diffusion:0.6b","https://huggingface.co/RemydreScarlet/qwen3-0.6b-diffusion-bd3lm-GGUF/resolve/fd3fb1978befe31cff16ab6cfcd4d5184cca0e9b/qwen3-bd3lm-q4_0.gguf",
     "0f13278bde4d700118c8cf13d293af897a8974e74293de887aa383c567352a8e",342059424L},
    {"gemma4:31b",GEMMA_URL,GEMMA_SHA,18323733440L},
    {"gemma4:31b-assistant",ASSISTANT_URL,
     "9f80df6099fa1fd7db71220ec9ee864d5ecff769878697dd5763e4285b15a1da",939042560L},
    {"gemma3:4b","https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/5a3566e716d80f709ed7b79817eaf7733d2a1fce/gemma-3-4b-it-Q4_K_M.gguf",
     "04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19",2489894016L},
    {"llama3.1:8b","https://huggingface.co/unsloth/Llama-3.1-8B-Instruct-GGUF/resolve/600b0020115fd6b17f0752848fe7b5a1be686bcd/Llama-3.1-8B-Instruct-Q4_K_M.gguf",
     "b3bdbf23b47d7e6bb791c99b206deb169cd5a96362a9e3399028df2faacdc506",4920739200L},
    {"qwen3:8b","https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf",
     "120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4",5027784512L},
    {"qwen3:30b","https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/d5b1d57bd0b504ac62ae6c725904e96ef228dc74/Qwen3-30B-A3B-Q4_K_M.gguf",
     "9f1a24700a339b09c06009b729b5c809e0b64c213b8af5b711b3dbdfd0c5ba48",18556686912L},
    {"bonsai:8b","https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/48516770dd04643643e9f9019a2a349cf26c5dbd/Bonsai-8B-Q1_0.gguf",
     "284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54",1158654496L},
    {"bitnet:2b","https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/a1f2f1c765812aa8af3f6eda4a313707064bba15/ggml-model-i2_s.gguf",
     "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162",1187801280L},
    {"falcon-e:1b","https://huggingface.co/tiiuae/Falcon-E-1B-Instruct-GGUF/resolve/f82aa38e19659d1eb397cc31ed92ff29994f2a30/ggml-model-i2_s.gguf",
     "feb7478007e916d26bb807cb1a01cc45ac16f197e355d8c30aed25e550ecd73b",666324256L},
    {"falcon-e:3b","https://huggingface.co/tiiuae/Falcon-E-3B-Instruct-GGUF/resolve/471ffd5912c4f752ed153eede5ad83100f627c88/ggml-model-i2_s.gguf",
     "acef6896311c5d0713d80e4c7f7bc2ffa1fa183d905e2ca9236545372f434255",999908608L},
    {"deepseek-v4-distill:9b","https://huggingface.co/Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF/resolve/e842f7426b567ec1e335d5cc348f4c86cdcf1453/Qwen3.5-9B-DeepSeek-V4-Flash-Q4_K_M.gguf",
     "9be227448d319e6a7acca8056b71bf7d9a2c6b2811986e6658a9dedc208d0ada",5629105408L},
    {"qwen3-coder:30b","https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
     "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad",18556689568L},
    {"glm-4.7-flash","https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf",
     "29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174",18312339808L},
    {"glm-4.6v-flash","https://huggingface.co/unsloth/GLM-4.6V-Flash-GGUF/resolve/c78a0727cb5ee489db2f218a212f613943023ee8/GLM-4.6V-Flash-Q4_K_M.gguf",
     "4f06cac67c0ad96cabe4b6a99123f02393e63a4aaacc03486e0939dac0df0f31",6166578784L},
    {"glm-4.6v-flash:mmproj","https://huggingface.co/unsloth/GLM-4.6V-Flash-GGUF/resolve/c78a0727cb5ee489db2f218a212f613943023ee8/mmproj-F16.gguf",
     "cbdf92acdfd2cbe3db4a94141d5e9dc60aa39bd7d365da5b3e3bc7366b007761",1786960000L},
    {"copaw-flash:9b","https://huggingface.co/bartowski/agentscope-ai_CoPaw-Flash-9B-GGUF/resolve/347aa7b9575ddcb8773381c9604d7b5327e42121/agentscope-ai_CoPaw-Flash-9B-Q4_K_M.gguf",
     "b52f47b86b7287c63c19379530a4021ed4c50de35be13b81deb655fd73b49329",5910783104L},
    {"sky-t1-flash:32b","https://huggingface.co/bartowski/Sky-T1-32B-Flash-GGUF/resolve/e79cdba26f7426e62952450066f5709e05cae36a/Sky-T1-32B-Flash-Q4_K_M.gguf",
     "ab0cd5e7898d841131b3f2ea2197ab8b7bbfb0b4f2846d32798fd725c63d845f",19851337088L},
    {"reka-flash:3.1","https://huggingface.co/bartowski/RekaAI_reka-flash-3.1-GGUF/resolve/763a6913e3e9851b58a8a019f3b50f2f2c559b07/RekaAI_reka-flash-3.1-Q4_K_M.gguf",
     "1536f4dbc281af78319a000150ff2e1a4b58120f07f43f5c55c4e564d77a1734",13610362720L},
    {"reka-flash:3","https://huggingface.co/bartowski/RekaAI_reka-flash-3-GGUF/resolve/02951df8711b30e85faaa672a4ec4c3c3c6c0e37/RekaAI_reka-flash-3-Q4_K_M.gguf",
     "8a32d0c9edb872d812223e1f64695fe4fbc2fe143f07e81aa4527003c5e505e0",13610362624L},
    {"micius-flash","https://huggingface.co/bartowski/zhiman-ai_Micius-Flash-GGUF/resolve/cfdbb77fdb9356a0cfed773609b6e243411995bc/zhiman-ai_Micius-Flash-Q4_K_M.gguf",
     "c9f79bd3553ba7f2e70d0cc584d2f38a4e4949ad9edf0256afa3351be0e6d113",17137833760L},
    {"salience-flash","https://huggingface.co/bartowski/vectionlabs_Salience-1.5-Flash-GGUF/resolve/97714dda410dc7fd57be7528dce710d610cf7d22/vectionlabs_Salience-1.5-Flash-Q4_K_M.gguf",
     "dfcd59d7b2513b20c5ca52d4c69de9171c9a8dafc04a6083cf11aa71db2f42f2",18702768704L},
    {"sophon:32b","https://huggingface.co/Xylolabs/Sophon-Realtime-32B-Flash-GGUF/resolve/b930bf05f8edc2590def3832f18a37b6a6282857/Sophon-Realtime-32B-Flash-Q4_K_M.gguf",
     "64ba04d78da04de3c02ec0a7104cd8587dc4c79b3d17a837ff0295a4c249929e",19762150752L},
    {"sophon:4b","https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF/resolve/baf989385031c4fb4d0d7abb0a74465447cd56d7/Sophon-Realtime-4B-Flash-Q4_K_M.gguf",
     "c01eac9a05ec3ad98766110ef317da4d80a900305ec21098f13f6cbaffea7936",2497280704L}
};

static int pin(const char *s) {
    for (int i=0;i<sizeof(pins)/sizeof(*pins);i++)
        if (!strcmp(s,pins[i].name) || !strcmp(s,pins[i].url)) return i;
    return -1;
}

int model_remote(const char *s) {
    return !strncmp(s,"https://",8) || !strncmp(s,"http://",7) || pin(s)>=0;
}

static int verify_file(const char *path,const char *expected,size_t bytes) {
    if (!expected) return 0;
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    if (!bytes) fprintf(stderr,"Verifying SHA-256 for %s\n",path);
    char hex[65];
    int bad=sha_stream(f,hex,bytes);
    fclose(f);
    if (!bad && !strcasecmp(hex,expected)) return 0;
    fprintf(stderr,"SHA-256 verification failed for %s\n",path);
    return 1;
}

static int verify(const char *path,const char *expected) {
    return verify_file(path,expected,0);
}

static int transfer(char *url,char *part,int resume) {
    pid_t pid=fork();
    if (pid<0) { perror("fork"); return 1; }
    if (!pid) {
        char *protocol=!strncmp(url,"https://",8) ? "=https" : "=http,https";
        char *args[]={"curl","-q","--globoff","--proto",protocol,"--fail","--location",
            "--connect-timeout","20","--retry","2","--speed-limit","1024","--speed-time","60",
            isatty(2) ? "--progress-bar" : "-sS","--output",part,"--continue-at",resume ? "-" : "0","--",url,NULL};
        execvp(args[0],args);
        perror("curl");
        _exit(1);
    }
    int status;
    while (waitpid(pid,&status,0)<0) if (errno!=EINTR) return 1;
    return !WIFEXITED(status) || WEXITSTATUS(status);
}

#define HUB_PREFIX "https://huggingface.co/"

// Translate file views from GitHub and the Hub. Keep release URLs, raw
// links and signed query parameters intact. Never use URL text as a path.
static int normalize(const char *source,char url[8192]) {
    if (strlen(source)>=8192 || strpbrk(source,"\r\n\t ")) return 1;
    strcpy(url,source);
    int github=!strncmp(url,"https://github.com/",19);
    int hub=!strncmp(url,HUB_PREFIX,strlen(HUB_PREFIX));
    if (github || hub) {
        char *owner=url+(github ? 19 : strlen(HUB_PREFIX));
        char *repo=strchr(owner,'/');
        char *kind=repo ? strchr(repo+1,'/') : NULL;
        if (kind && !strncmp(kind,"/blob/",6) && kind<url+strcspn(url,"?#")) {
            int n=snprintf(url,8192,"https://%s/%.*s/%s%s",github ? "raw.githubusercontent.com" :
                "huggingface.co",(int)(kind-owner),source+(owner-url),hub ? "resolve/" : "",
                source+(kind-url)+6);
            if (n<0 || n>=8192) return 1;
        }
    }
    return strncmp(url,"https://",8) && strncmp(url,"http://",7);
}

int diffusion_mode(const char *source) {
    int i=pin(source);
    if (i<0) return 0;
    const char *name=pins[i].name;
    if (!strcmp(name,"mdlm:11m") || !strcmp(name,"qwen3-mdlm:0.6b")) return 1;
    return !strcmp(name,"qwen3-diffusion:0.6b") || !strcmp(name,"qwen3-bd3lm:0.6b") ? 2 : 0;
}

static void cache_path(const char *url,char *path) {
    if (!strcmp(url,MDLM_URL "model.safetensors")) { strcpy(path,"build/models/qwen3-mdlm/model.safetensors"); return; }
    if (!strcmp(url,BLOCK_URL "model.safetensors")) { strcpy(path,"build/models/qwen3-bd3lm/model.safetensors"); return; }
    if (!strcmp(url,SHAKESPEARE_URL)) { strcpy(path,"build/models/mdlm-11m.safetensors"); return; }
    if (!strcmp(url,ASSISTANT_URL)) { strcpy(path,GEMMA_ASSISTANT_PATH); return; }
    char key[65];
    sha_text(url,key);
    snprintf(path,1024,"build/models/%s.gguf",key);
}

const ModelPin *model_pin(int index,char path[1024]) {
    static const ModelPin ink={"inkling:sq15",INK_URL INK_FILE,INK_SHA,INK_BYTES};
    if (!index) { strcpy(path,INK_PATH); return &ink; }
    if (index<1 || index>sizeof(pins)/sizeof(*pins)) return NULL;
    const ModelPin *p=pins+index-1;
    cache_path(p->url,path);
    return p;
}

static int directory(const char *path,int mode) {
    if (!mkdir(path,mode) || errno==EEXIST) return 0;
    perror(path);
    return 1;
}

static int model_dir(void) {
    return directory("build",0755) || directory("build/models",0700);
}

static int fetch(char *url,const char *path,const char *sha,const char *pin_sha,int gguf) {
    char lock[1040],part[1040];
    // Only the final rename publishes a checkpoint. Readers can use
    // that immutable file while another process still holds the writer
    // lock. A miss must check again after winning the lock.
    GgufInfo info;
    if (!access(path,F_OK)) return verify(path,sha) || (gguf && gguf_probe(path,&info,1));
    snprintf(lock,sizeof(lock),"%s.lock",path);
    snprintf(part,sizeof(part),"%s.part",path);
    if (!strncmp(path,"build/models/",13) && model_dir()) return 1;
    int fd=open(lock,O_CREAT|O_RDWR|O_NOFOLLOW,0600);
    if (fd<0) { perror(lock); return 1; }
    int bad=1;
    if (flock(fd,LOCK_EX)) { perror(lock); goto done; }
    if (!access(path,F_OK)) {
        bad=verify(path,sha) || (gguf && gguf_probe(path,&info,1));
        goto done;
    }
    if (pin_sha) sha=pin_sha;
    // Resume only when the final digest is known. A changed URL must
    // never splice two different revisions into a published model.
    if (!sha) unlink(part);
    int tmp=open(part,O_CREAT|O_WRONLY|O_NOFOLLOW,0600);
    if (tmp<0) { perror(part); goto done; }
    close(tmp);
    if (transfer(url,part,sha!=NULL)) {
        if (!sha) unlink(part);
        fprintf(stderr,"Model download failed\n");
        goto done;
    }
    if (verify(part,sha) || (gguf && gguf_probe(part,&info,1))) { unlink(part); goto done; }
    if (rename(part,path)) { perror(path); goto done; }
    bad=0;
done:
    close(fd);
    return bad;
}

// Both snapshots share the same config and tokenizer. Publish the weights
// last so a newly cached snapshot always has the files needed to open it.
static int snapshot(const ModelPin *p,char *path,int full) {
    static const struct { const char *name,*sha; } files[]={
        {"config.json","02494589af3c9284b381929c576e5865c8f026b5bfed4b9a08d1b38bd4b8623e"},
        {"vocab.json","ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"},
        {"merges.txt","8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"},
        {"tokenizer_config.json","ffe505983791f3fd517c246cc8fb173bbefc2ef657ce9cf2182ac9d97951f77b"}
    };
    cache_path(p->url,path);
    char url[1024],item[1024],dir[1024];
    int prefix=strrchr(p->url,'/')-p->url;
    strcpy(dir,path);
    *strrchr(dir,'/')=0;
    if (model_dir() || directory(dir,0700)) return 1;
    for (int i=0;i<sizeof(files)/sizeof(*files);i++) {
        snprintf(url,sizeof(url),"%.*s/%s",prefix,p->url,files[i].name);
        snprintf(item,sizeof(item),"%s/%s",dir,files[i].name);
        if (fetch(url,item,files[i].sha,NULL,0)) return 1;
    }
    strcpy(url,p->url);
    struct stat st;
    return fetch(url,path,full ? p->sha : NULL,p->sha,0) || stat(path,&st) || st.st_size!=p->bytes;
}

// Return the length of OWNER/REPO only for Hub repository landing pages.
static int hub_repo(const char *source) {
    if (strncmp(source,HUB_PREFIX,strlen(HUB_PREFIX))) return 0;
    const char *owner=source+strlen(HUB_PREFIX);
    size_t n=strcspn(owner,"?#");
    if (n && owner[n-1]=='/') n--;
    const char *slash=memchr(owner,'/',n);
    if (!slash || slash==owner || slash+1>=owner+n || n>=8192 ||
        memchr(slash+1,'/',owner+n-slash-1)) return 0;
    return (int)n;
}

static int download(const char *source,const char *sha,char *path,int full) {
    int idx=pin(source);
    if (idx>=0) source=pins[idx].url;
    char url[8192];
    if (normalize(source,url)) {
        fprintf(stderr,"Expected a direct HTTP(S) URL to a GGUF file\n");
        return 1;
    }
    int repo=hub_repo(url);
    if (repo) {
        fprintf(stderr,"Hugging Face repository URL requires a GGUF filename.\n"
            "Choose a file at " HUB_PREFIX "%.*s/tree/main\n"
            "Usage: cfllm pull %.*s FILE.gguf\n",
            repo,url+strlen(HUB_PREFIX),repo,url+strlen(HUB_PREFIX));
        return 1;
    }
    idx=pin(url);
    if (idx>=0 && sha && strcasecmp(sha,pins[idx].sha)) {
        fprintf(stderr,"Digest differs from pinned %s\n",pins[idx].name);
        return 1;
    }
    if (!strcmp(url,MDLM_URL "model.safetensors") || !strcmp(url,BLOCK_URL "model.safetensors"))
        return snapshot(pins+idx,path,full || sha);
    // Require the exact digest for pinned SafeTensors models
    // even on a cache hit, before bypassing the GGUF metadata probe.
    int safe=idx>=0 && (!strcmp(url,ASSISTANT_URL) || !strcmp(url,SHAKESPEARE_URL));
    if (safe) sha=pins[idx].sha;
    cache_path(url,path);
    return fetch(url,path,sha,idx>=0 ? pins[idx].sha : NULL,!safe);
}

static int inkling(int argc,char **argv) {
    int tokens=0,full=0,draft=0,offline=0;
    const char *model=NULL;
    for (int i=3;i<argc;i++) {
        const char *s=argv[i];
        if (!tokens && !strcmp(s,"--tokenizer")) tokens=1;
        else if (!full && !strcmp(s,"--verify")) full=1;
        else if (!draft && !strcmp(s,"--draft")) draft=1;
        else if (!offline && !strcmp(s,"--check")) offline=1;
        else if (i==3 && *s && *s!='-' && strlen(s)<960) model=s;
        else return cli_usage("pull");
    }
    int download=!model && !tokens && !draft && !offline;
    if (!model) model=INK_PATH;
    const char *slash=strrchr(model,'/');
    int prefix=slash ? slash-model+1 : 0;
    char path[1024],url[1024];
    // Explicit paths always refer to an existing pack. Never fetch 14 GB
    // when the user requested only the tokenizer or a draft beside it.
    if (download) {
        strcpy(url,INK_URL INK_FILE);
        if (fetch(url,model,INK_SHA,NULL,0)) return 1;
    } else {
        struct stat st;
        if (stat(model,&st) || st.st_size!=INK_BYTES) {
            fprintf(stderr,"Missing or invalid SQ15 pack %s\n",model);
            return 1;
        }
        const char *header="2e0416e4de6c8417959e3b96a665b21a8d1ccb45de8d4c83beff5d02caee8b90";
        if (full ? verify(model,INK_SHA) : verify_file(model,header,4096)) return 1;
    }
    snprintf(path,sizeof(path),"%.*sstrata-tokenizer",prefix,model);
    if (!offline && directory(path,0700)) return 1;
    for (size_t i=0;i<sizeof(tokenizer)/sizeof(*tokenizer);i++) {
        snprintf(path,sizeof(path),"%.*sstrata-tokenizer/%s",prefix,model,tokenizer[i].name);
        snprintf(url,sizeof(url),INK_URL "strata-tokenizer/%s",tokenizer[i].name);
        if (offline ? verify(path,tokenizer[i].sha) : fetch(url,path,tokenizer[i].sha,NULL,0)) return 1;
    }
    if (draft) {
        snprintf(path,sizeof(path),"%.*sdflash2.safetensors",prefix,model);
        strcpy(url,DRAFT_URL);
        if (offline ? verify(path,DRAFT_SHA) : fetch(url,path,DRAFT_SHA,NULL,0)) return 1;
    }
    puts(model);
    return 0;
}

const char *model_path(const char *source,char cache[1024]) {
    if (!model_remote(source)) return source;
    return download(source,NULL,cache,0) ? NULL : cache;
}

// A bundle is a directory, never pass it to the single-file GGUF loader.
const ModelPin *bundle_pin(int b,char path[1024],int *complete) {
    static ModelPin views[sizeof(bundles)/sizeof(*bundles)];
    if (b<0 || b>=sizeof(views)/sizeof(*views)) return NULL;
    strcpy(path,bundles[b].dir);
    *complete=1;
    long bytes=0;
    for (int i=0;i<sizeof(bundle_files)/sizeof(*bundle_files);i++) {
        if (bundle_files[i].bundle!=b) continue;
        char file[1024];
        struct stat st;
        snprintf(file,sizeof(file),"%s/%s",path,bundle_files[i].file);
        bytes+=bundle_files[i].size;
        if (stat(file,&st) || !S_ISREG(st.st_mode) || st.st_size!=bundle_files[i].size ||
            access(file,R_OK)) *complete=0;
    }
    views[b]=(ModelPin){bundles[b].name,bundles[b].url,NULL,bytes};
    return views+b;
}

static int pull_bundle(int b) {
    char path[1024],url[1024];
    const char *dir=bundles[b].dir;
    if (model_dir() || directory(dir,0700)) return 1;
    for (int i=0;i<sizeof(bundle_files)/sizeof(*bundle_files);i++) {
        if (bundle_files[i].bundle!=b) continue;
        snprintf(path,sizeof(path),"%s/%s",dir,bundle_files[i].file);
        snprintf(url,sizeof(url),"%s%s",bundles[b].url,bundle_files[i].file);
        if (fetch(url,path,bundle_files[i].digest,NULL,0)) return 1;
    }
    puts(dir);
    return 0;
}

int pull_model(int argc,char **argv) {
    char url[8192],path[1024];
    const char *sha=NULL;
    if (argc>=3 && !strcmp(argv[2],"inkling:sq15")) return inkling(argc,argv);
    if (argc==3)
        for (int b=0;b<sizeof(bundles)/sizeof(*bundles);b++)
            if (!strcmp(argv[2],bundles[b].name)) return pull_bundle(b);
    if (argc==3 && !strcmp(argv[2],"--list")) {
        puts("Shortcut                 File GB  Source");
        const ModelPin *p;
        int complete;
        for (int b=0;(p=bundle_pin(b,path,&complete));b++)
            printf("%-23s %7.2f  %s\n",p->name,p->bytes/1e9,complete ? path : p->url);
        for (int i=0;(p=model_pin(i,path));i++) {
            struct stat st;
            int cached=!stat(path,&st) && S_ISREG(st.st_mode) && st.st_size==p->bytes;
            printf("%-23s %7.2f  %s\n",p->name,p->bytes/1e9,cached ? path : p->url);
        }
        return 0;
    }
    if (argc>=5 && !strcmp(argv[argc-2],"--sha256")) {
        sha=argv[argc-1];
        if (strlen(sha)!=64 || strspn(sha,"0123456789abcdefABCDEF")!=64) goto usage;
        argc-=2;
    }
    if (argc!=3 && argc!=4) goto usage;
    const char *source=argv[2];
    if (argc==4) {
        if (!*argv[3] || *argv[3]=='/') goto usage;
        int n=hub_repo(source);
        const char *rev="main";
        if (n) source+=strlen(HUB_PREFIX);
        else {
            const char *at=strchr(source,'@');
            n=at ? at-source : strlen(source);
            const char *slash=strchr(source,'/');
            if (!slash || slash==source || slash+1>=source+n || strchr(slash+1,'/') ||
                strpbrk(source,"?#:") || (at && !at[1])) goto usage;
            if (at) rev=at+1;
        }
        int len=snprintf(url,sizeof(url),HUB_PREFIX "%.*s/resolve/%s/%s",n,source,rev,argv[3]);
        if (len<0 || len>=sizeof(url)) goto usage;
        source=url;
    }
    if (download(source,sha,path,1)) return 1;
    puts(path);
    return 0;
usage:
    return cli_usage("pull");
}
