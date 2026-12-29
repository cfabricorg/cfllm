// Inventory only. A reserved token can survive removal of an entire encoder.
#include "capabilities.h"
#include "cli.h"
#include "output.h"
#include "pull.h"
#include "models/gguf.h"
#include "models/safetensors.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

enum { NONE, CHAT, TOOLS, THINK, FIM, IMAGE, VIDEO, VISION, AUDIO, VOICE, MTP, CAPS };
static const char *names[]={"","chat","tools","thinking","fim","image","video","vision","audio","voice","mtp"};
const char *capability_name(int id) { return names[id]; }

int capability_id(const char *name) {
    for (int i=1;i<CAPS;i++) if (!strcasecmp(name,names[i])) return i;
    if (!strcasecmp(name,"tts") || !strcasecmp(name,"speech")) return VOICE;
    if (!strcasecmp(name,"reasoning")) return THINK;
    if (!strcasecmp(name,"tool")) return TOOLS;
    fprintf(stderr,"Unknown capability '%s'. Choose",name);
    for (int i=1;i<CAPS;i++) fprintf(stderr," %s",names[i]);
    fputc('\n',stderr);
    return 0;
}

// Match whole fields in control spellings such as <|begin_of_image|>,
// <tool_call|> and <|content_invoke_tool_json|>. Ordinary BPE words
// and partial matches such as "im_start" never imply image support.
int capability_marker(const Word *w) {
    if (!w->kind || !w->spelling) return NONE;
    const char *p=w->spelling;
    int match=NONE;
    static const struct { const char *key; int id; } keys[]={
        {"tool",TOOLS},{"tools",TOOLS},{"call",TOOLS},{"function",TOOLS},
        {"tts",VOICE},{"voice",VOICE},{"speech",VOICE},{"audio",AUDIO},
        {"box",VISION},{"quad",VISION},{"vision",VISION},{"visual",VISION},{"image",IMAGE},{"img",IMAGE},{"video",VIDEO},
        {"think",THINK},{"thinking",THINK},{"reasoning",THINK},{"fim",FIM},
        {"turn",CHAT},{"message",CHAT},{"user",CHAT},{"assistant",CHAT},{"system",CHAT},
        {"im",CHAT},{NULL}
    };
    const char *sep="<>|/[]_:-";
    if (!strcmp(p,"<|start|>") || !strcmp(p,"<|end|>")) return CHAT;
    if (!strncmp(p,"<|object_ref_",13)) return VISION;
    while (*p) {
        p+=strspn(p,sep);
        size_t n=strcspn(p,sep);
        if (!n) break;
        for (int i=0;keys[i].key;i++) if (strlen(keys[i].key)==n && !strncasecmp(p,keys[i].key,n)) {
            if (keys[i].id!=CHAT) return keys[i].id;
            match=CHAT;
        }
        p+=n;
    }
    return match;
}

typedef struct { long bytes; int tensors,markers; } Evidence;

// Restrict component names to top-level modules. A language-model MLP
// or a chat template never counts as dedicated tool or media weights.
static int component(const char *s) {
    if (!strncmp(s,"model.",6)) s+=6;
    static const struct { const char *prefix; int id; } known[]={
        {"visual.",VISION},{"vision_tower.",VISION},{"vision_model.",VISION},
        {"vision_encoder.",VISION},{"v.",VISION},{"mm.",VISION},
        {"image_encoder.",IMAGE},{"video_encoder.",VIDEO},
        {"audio.",AUDIO},{"audio_tower.",AUDIO},{"audio_encoder.",AUDIO},{"a.",AUDIO},
        {"tts.",VOICE},{"talker.",VOICE},{"speech_decoder.",VOICE},{"mtp.",MTP},{NULL}
    };
    for (int i=0;known[i].prefix;i++)
        if (!strncmp(s,known[i].prefix,strlen(known[i].prefix))) return known[i].id;
    return NONE;
}

static int account(Evidence *e,long bytes) {
    if (bytes<0 || (e->bytes>=0 && LONG_MAX-e->bytes<bytes)) return 1;
    e->tensors++;
    if (!bytes) e->bytes=-1; // GGUF encoding with unknown block size.
    else if (e->bytes>=0) e->bytes+=bytes;
    return 0;
}

static int gguf_components(const char *path,Evidence *rows) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    GgufInfo info;
    int bad=gguf_header(f,&info,NULL,NULL);
    for (long i=0;!bad && i<info.tensors;i++) {
        GgufTensor t;
        if (gguf_tensor(f,info.alignment,&t)) { bad=1; break; }
        int id=component(t.name);
        if (id) bad=account(rows+id,gguf_bytes(&t));
    }
    fclose(f);
    return bad;
}

static int shard(const char *path,Evidence *rows) {
    TensorFile f;
    if (tensor_open(&f,path,0)) return 1;
    Json *j=&f.json;
    int bad=0;
    for (size_t i=2;!bad && i<j->count;i=j->tokens[i+1].next) {
        char *key=json_string(j,i);
        if (!key) { bad=1; break; }
        int id=component(key);
        free(key);
        Tensor t;
        if (id) bad=tensor_at(&f,i+1,&t) || account(rows+id,t.bytes);
    }
    tensor_close(&f);
    return bad;
}

// Visit only shards containing known components. A tokenizer directory
// alone is sufficient for a marker inventory.
static int components(const char *path,Evidence *rows) {
    struct stat st;
    if (stat(path,&st)) return 0;
    if (!S_ISDIR(st.st_mode)) {
        if (gguf_magic(path)) return gguf_components(path,rows);
        const char *ext=strrchr(path,'.');
        return ext && !strcmp(ext,".safetensors") && shard(path,rows);
    }
    char file[1200],files[64][128];
    snprintf(file,sizeof(file),"%s/model.safetensors.index.json",path);
    if (access(file,F_OK)) {
        snprintf(file,sizeof(file),"%s/model.safetensors",path);
        return !access(file,F_OK) && shard(file,rows);
    }
    TensorFile index;
    if (tensor_open(&index,file,1)) return 1;
    Json *j=&index.json;
    size_t map=json_get(j,1,"weight_map");
    int count=0,bad=!json_is(j,map,'{');
    for (size_t i=map+1;!bad && i<j->tokens[map].next;i=j->tokens[i+1].next) {
        char *key=json_string(j,i);
        if (!key) { bad=1; break; }
        int id=component(key);
        free(key);
        if (!id) continue;
        char *name=json_string(j,i+1);
        if (!name || !*name || strlen(name)>=128 || strchr(name,'/')) bad=1;
        else {
            int k=0;
            while (k<count && strcmp(name,files[k])) k++;
            if (k==64) bad=1;
            else if (k==count) strcpy(files[count++],name);
        }
        free(name);
    }
    tensor_close(&index);
    for (int i=0;!bad && i<count;i++) {
        snprintf(file,sizeof(file),"%s/%s",path,files[i]);
        bad=shard(file,rows);
    }
    return bad;
}

static void listing(const Vocabulary *v,Evidence *rows,int filter,int limit,int projector) {
    for (int i=0;i<v->size;i++) rows[capability_marker(v->words+i)].markers++;
    if (cli_json) printf("{\"vocab_size\":%d,\"projector\":%s,\"capabilities\":[",v->size,projector ? "true" : "false");
    else {
        printf("Tokenizer ID span  %d%s\n\n",v->size,projector ? "    Includes external projector" : "");
        puts("CAPABILITY  MARKERS  TENSORS     PAYLOAD  TOKEN ID AND SPELLING");
    }
    int printed=0;
    for (int c=1;c<CAPS;c++) {
        if (filter && c!=filter) continue;
        Evidence *e=rows+c;
        if (cli_json) {
            printf("%s{\"name\":\"%s\",\"markers\":%d,\"tensors\":%d,\"bytes\":",printed++ ? "," : "",
                   names[c],e->markers,e->tensors);
            if (e->bytes<0) fputs("null",stdout);
            else printf("%ld",e->bytes);
            fputs(",\"tokens\":[",stdout);
        } else {
            printf("%-10s %8d %8d ",names[c],e->markers,e->tensors);
            if (e->bytes<=0) printf("%11s",e->bytes ? "unknown" : "-");
            else if (e->bytes<1048576) printf("%9ld B",e->bytes);
            else printf("%7.1f MiB",e->bytes/1048576.0);
        }
        int shown=0;
        for (int i=0;i<v->size && (!limit || shown<limit);i++) {
            const Word *w=v->words+i;
            if (capability_marker(w)!=c) continue;
            if (cli_json) printf("%s{\"id\":%d,\"text\":",shown ? "," : "",i);
            else printf("%s  %d=",shown ? "\n                                        " : "",i);
            print_word(w);
            if (cli_json) putchar('}');
            shown++;
        }
        if (cli_json) fputs("]}",stdout);
        else {
            if (shown<e->markers) printf("  +%d",e->markers-shown);
            putchar('\n');
        }
    }
    if (cli_json) puts("]}");
    else puts("\nMarkers are tokenizer entries. Tensors count dedicated weights only.\n"
              "Vision can serve both images and video. Use --cap NAME for all markers.");
}

int inspect_capabilities(int argc,char **argv) {
    const char *source=NULL,*projector=NULL;
    int filter=0,limit=-1,all=0;
    for (int i=2;i<argc;i++) {
        const char *s=argv[i];
        if ((!strcmp(s,"--caps") || !strcmp(s,"--capabilities")) && !all) all=1;
        else if (!strcmp(s,"--cap") && i+1<argc && !filter) {
            filter=capability_id(argv[++i]);
            if (!filter) return 1;
        } else if (!strcmp(s,"--mmproj") && i+1<argc && !projector) projector=argv[++i];
        else if (!strcmp(s,"--limit") && i+1<argc && limit<0) {
            char *end;
            s=argv[++i];
            long n=strtol(s,&end,10);
            if (s==end || *end || n<0 || n>1048576) return cli_usage("inspect");
            limit=n;
        } else if (*s!='-' && !source) source=s;
        else return cli_usage("inspect");
    }
    if (!source) return cli_usage("inspect");
    Evidence rows[CAPS]={0};
    Vocabulary v={0};
    char path[1024],cache[1024];
    int bad=vocabulary_target(&v,source,path) || components(path,rows);
    if (!bad && projector) {
        const char *file=model_path(projector,cache);
        int before=rows[VISION].tensors;
        bad=!file || gguf_components(file,rows) || rows[VISION].tensors==before;
    }
    if (!bad) listing(&v,rows,filter,limit<0 ? (cli_json || filter ? 0 : 1) : limit,projector!=NULL);
    else fprintf(stderr,"Cannot inspect capability metadata for %s\n",source);
    vocabulary_free(&v);
    return bad || ferror(stdout);
}
