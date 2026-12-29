// Download a single data file. No shell, repository checkout or model code.
#include "pull.h"
#include "models/gguf.h"
#include "sha256.h"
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

static const struct { const char *name,*url,*sha; long bytes; } pins[]={
    {"gemma4:31b",GEMMA_URL,GEMMA_SHA,18323733440L},
    {"gemma4:31b-assistant",ASSISTANT_URL,
     "9f80df6099fa1fd7db71220ec9ee864d5ecff769878697dd5763e4285b15a1da",939042560L},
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

static void finish(CfPkgSha256 *s,char hex[65]) {
    unsigned char digest[32];
    cfpkg_sha256_final(s,digest);
    cfpkg_sha256_hex(digest,hex);
}

static int verify(const char *path,const char *expected) {
    if (!expected) return 0;
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    fprintf(stderr,"Verifying SHA-256 for %s\n",path);
    CfPkgSha256 s;
    cfpkg_sha256_init(&s);
    unsigned char buf[65536];
    size_t n,total=0;
    while ((n=fread(buf,1,sizeof(buf),f))) {
        cfpkg_sha256_update(&s,buf,n);
        total+=n;
        if (!(total%1073741824) && isatty(2))
            fprintf(stderr,"  Hashed %zu GiB\n",total/1073741824);
    }
    int bad=ferror(f);
    fclose(f);
    char hex[65];
    finish(&s,hex);
    if (!bad && !strcasecmp(hex,expected)) return 0;
    fprintf(stderr,"SHA-256 verification failed for %s\n",path);
    return 1;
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

// Translate file views from GitHub and the Hub. Keep release URLs, raw
// links and signed query parameters intact. Never use URL text as a path.
static int normalize(const char *source,char url[8192]) {
    if (strlen(source)>=8192 || strpbrk(source,"\r\n\t ")) return 1;
    strcpy(url,source);
    int github=!strncmp(url,"https://github.com/",19);
    int hub=!strncmp(url,"https://huggingface.co/",23);
    if (github || hub) {
        char *owner=url+(github ? 19 : 23);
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

static void cache_path(const char *url,char *path) {
    if (!strcmp(url,ASSISTANT_URL)) { strcpy(path,GEMMA_ASSISTANT_PATH); return; }
    char key[65];
    CfPkgSha256 hash;
    cfpkg_sha256_init(&hash);
    cfpkg_sha256_update(&hash,url,strlen(url));
    finish(&hash,key);
    snprintf(path,1024,"build/models/%s.gguf",key);
}

static int download(const char *source,const char *sha,char *path) {
    int idx=pin(source);
    if (idx>=0) source=pins[idx].url;
    char url[8192],lock[1024],part[1024];
    if (normalize(source,url)) {
        fprintf(stderr,"Expected a direct HTTP(S) URL to a GGUF file\n");
        return 1;
    }
    idx=pin(url);
    if (idx>=0 && sha && strcasecmp(sha,pins[idx].sha)) {
        fprintf(stderr,"Digest differs from pinned %s\n",pins[idx].name);
        return 1;
    }
    // Only the pinned assistant is SafeTensors. Require the exact digest
    // even on a cache hit, before bypassing the GGUF metadata probe.
    int assistant=idx>=0 && !strcmp(url,ASSISTANT_URL);
    if (assistant) sha=pins[idx].sha;
    cache_path(url,path);
    // Only the final rename publishes a checkpoint. Readers can use
    // that immutable file while another process still holds the writer
    // lock. A miss must check again after winning the lock.
    GgufInfo info;
    if (!access(path,F_OK)) return verify(path,sha) || (!assistant && gguf_probe(path,&info,1));
    snprintf(lock,sizeof(lock),"%s.lock",path);
    snprintf(part,sizeof(part),"%s.part",path);
    if ((mkdir("build",0755) && errno!=EEXIST) ||
        (mkdir("build/models",0700) && errno!=EEXIST)) { perror("build/models"); return 1; }
    int fd=open(lock,O_CREAT|O_RDWR|O_NOFOLLOW,0600);
    if (fd<0) { perror(lock); return 1; }
    int bad=1;
    if (flock(fd,LOCK_EX)) { perror(lock); goto done; }
    if (!access(path,F_OK)) {
        bad=verify(path,sha) || (!assistant && gguf_probe(path,&info,1));
        goto done;
    }
    if (idx>=0) sha=pins[idx].sha;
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
    if (verify(part,sha) || (!assistant && gguf_probe(part,&info,1))) { unlink(part); goto done; }
    if (rename(part,path)) { perror(path); goto done; }
    bad=0;
done:
    close(fd);
    return bad;
}

const char *model_path(const char *source,char cache[1024]) {
    if (pin(source)<0 && strncmp(source,"https://",8) &&
        strncmp(source,"http://",7)) return source;
    return download(source,NULL,cache) ? NULL : cache;
}

int pull_model(int argc,char **argv) {
    char url[8192],path[1024];
    const char *sha=NULL;
    if (argc==3 && !strcmp(argv[2],"--list")) {
        puts("Shortcut                 File GB  Source");
        for (int i=0;i<sizeof(pins)/sizeof(*pins);i++) {
            struct stat st;
            cache_path(pins[i].url,path);
            int cached=!stat(path,&st) && S_ISREG(st.st_mode) && st.st_size==pins[i].bytes;
            printf("%-23s %7.2f  %s\n",pins[i].name,pins[i].bytes/1e9,cached ? path : pins[i].url);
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
        const char *rev=strchr(source,'@');
        int n=rev ? rev-source : strlen(source);
        const char *slash=strchr(source,'/');
        if (!slash || slash==source || slash+1>=source+n || strchr(slash+1,'/') ||
            strpbrk(source,"?#:") || (rev && !rev[1]) || !*argv[3] || *argv[3]=='/') goto usage;
        int len=snprintf(url,sizeof(url),"https://huggingface.co/%.*s/resolve/%s/%s",
                         n,source,rev ? rev+1 : "main",argv[3]);
        if (len<0 || len>=sizeof(url)) goto usage;
        source=url;
    }
    if (download(source,sha,path)) return 1;
    puts(path);
    return 0;
usage:
    fprintf(stderr,"cfllm pull --list\n"
                   "cfllm pull URL|SHORTCUT [--sha256 HEX]\n"
                   "cfllm pull OWNER/REPO[@REV] FILE [--sha256 HEX]\n");
    return 1;
}
