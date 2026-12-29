// Script groups are approximate. Separate undecodable byte fragments from
// punctuation and do not assign a multilingual piece to just one script.
#include "vocabulary.h"
#include "capabilities.h"
#include "output.h"
#include "cli.h"
#include "guide.h"
#include "timing.h"
#include "models/qwen4.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>

enum { SPECIAL, BYTES, COMMON, MIXED, OTHER, LATIN, GREEK, CYRILLIC, HEBREW,
       ARABIC, DEVANAGARI, BENGALI, GURMUKHI, GUJARATI, ODIA, TAMIL, TELUGU,
       KANNADA, MALAYALAM, SINHALA, THAI, HAN, KANA, HANGUL, GROUPS };
// --languages reports these names. --vocab also accepts the aliases below.
static const char *groups[]={
    "special","bytes","common","mixed","other","latin","greek","cyrillic","hebrew",
    "arabic","devanagari","bengali","gurmukhi","gujarati","odia","tamil","telugu",
    "kannada","malayalam","sinhala","thai","han","kana","hangul"
};
static const struct { const char *name,*alt; int first,last; } aliases[]={
    {"english",NULL,LATIN,LATIN},
    {"russian","ru",CYRILLIC,CYRILLIC},
    {"hindi","hi",DEVANAGARI,DEVANAGARI},
    {"chinese","zh",HAN,HAN},
    {"korean",NULL,HANGUL,HANGUL},
    {"japanese",NULL,HAN,KANA},
    {"indic","indian",DEVANAGARI,MALAYALAM},
    {"all",NULL,0,GROUPS-1},
    {NULL}
};
const char *word_group(int group) { return groups[group]; }

void vocabulary_help(void) {
    fputs("\nVocabulary groups (--vocab)",stdout);
    for (int g=0;g<GROUPS;g++) printf("%s%s",g%8 ? " " : "\n  ",groups[g]);
    puts("\nAliases");
    for (int i=0;aliases[i].name;i++) {
        printf("  %s",aliases[i].name);
        if (aliases[i].alt) printf(" or %s",aliases[i].alt);
        int first=aliases[i].first,last=aliases[i].last;
        if (!first && last==GROUPS-1) puts(" = every group");
        else {
            for (int g=first;g<=last;g++) printf("%s%s",g==first ? " = " : ",",groups[g]);
            putchar('\n');
        }
    }
}

static int script(int c) {
    if ((c>='a' && c<='z') || (c>='A' && c<='Z') ||
        (c>=192 && c<=0x24f && c!=215 && c!=247) || (c>=0x1e00 && c<=0x1eff)) return LATIN;
    if (c<192 || (c>=0x300 && c<0x370) || (c>=0x2000 && c<=0x303f) ||
        (c>=0xff01 && c<=0xff65) || (c>=0x1f000 && c<=0x1faff)) return COMMON;
    if ((c>=0x370 && c<0x400) || (c>=0x1f00 && c<0x2000)) return GREEK;
    if ((c>=0x400 && c<=0x52f) || (c>=0xa640 && c<=0xa69f)) return CYRILLIC;
    if (c>=0x590 && c<=0x5ff) return HEBREW;
    if ((c>=0x600 && c<=0x6ff) || (c>=0x750 && c<=0x77f) || (c>=0x870 && c<0x900)) return ARABIC;
    if (c>=0x900 && c<0xe00) return DEVANAGARI+(c-0x900)/128;
    if (c>=0xe00 && c<=0xe7f) return THAI;
    if ((c>=0x3400 && c<=0x4dbf) || (c>=0x4e00 && c<=0x9fff) ||
        (c>=0xf900 && c<=0xfaff) || (c>=0x20000 && c<=0x323af)) return HAN;
    if ((c>=0x3040 && c<=0x30ff) || (c>=0x31f0 && c<=0x31ff)) return KANA;
    if ((c>=0x1100 && c<=0x11ff) || (c>=0x3130 && c<=0x318f) ||
        (c>=0xac00 && c<=0xd7af)) return HANGUL;
    return OTHER;
}

static int scalar(const unsigned char **p) {
    unsigned c=*(*p)++;
    if (c<128) return c;
    if (c<194 || c>244) return -1;
    int n=c<224 ? 1 : c<240 ? 2 : 3;
    c&=63>>n;
    for (int i=0;i<n;i++) {
        unsigned b=*(*p)++;
        if ((b&192)!=128) return -1;
        c=(c<<6)+(b&63);
    }
    if ((n==2 && c<2048) || (n==3 && c<65536) || (c>=0xd800 && c<=0xdfff) || c>0x10ffff) return -1;
    return c;
}

int word_decode(Word *w,int byte_level,int fragment) {
    w->text=w->spelling;
    if (w->kind) { w->group=SPECIAL; return 0; }
    w->group=BYTES;
    if (fragment) return 0;
    const unsigned char *p=(unsigned char *)w->spelling;
    if (byte_level) {
        char *plain=malloc(strlen(w->spelling)+1);
        if (!plain) return 1;
        int n=0;
        while (*p) {
            int c=scalar(&p);
            // Invert the byte-to-Unicode alphabet used by GPT-style BPE.
            if (c>=256 && c<=288) c-=256;
            else if (c>=289 && c<=322) c-=162;
            else if (c==323) c=173;
            else if (c<33 || c>255 || (c>=127 && c<=160) || c==173) { n=0; break; }
            if (!c) { free(plain); return 0; }
            plain[n++]=c;
        }
        plain[n]=0;
        if (n) w->text=plain;
        else free(plain);
    } else if (strstr(w->spelling,"▁")) {
        char *plain=strdup(w->spelling);
        if (!plain) return 1;
        char *out=plain;
        while (*p) {
            if (!strncmp((const char *)p,"▁",3)) { *out++=' '; p+=3; }
            else *out++=*p++;
        }
        *out=0;
        w->text=plain;
    }
    p=(unsigned char *)w->text;
    int group=COMMON;
    while (*p) {
        int c=scalar(&p);
        if (c<0) {
            if (w->text!=w->spelling) free(w->text);
            w->text=w->spelling;
            return 0;
        }
        int g=script(c);
        if (g==COMMON) continue;
        if (group==COMMON) group=g;
        else if (group!=g) group=MIXED;
    }
    w->group=group;
    return 0;
}

static int group_range(const char *s,int *a,int *b) {
    for (int i=0;i<GROUPS;i++) if (!strcasecmp(s,groups[i])) { *a=*b=i; return 1; }
    for (int i=0;aliases[i].name;i++) {
        if (!strcasecmp(s,aliases[i].name) || (aliases[i].alt && !strcasecmp(s,aliases[i].alt))) {
            *a=aliases[i].first; *b=aliases[i].last; return 1;
        }
    }
    return 0;
}

// A leading exclusion starts from all IDs. Apply terms in order, then
// restore every protected ID, even when it lies inside an excluded range.
int vocabulary_select(Vocabulary *v,const char *spec) {
    if (!spec) spec="all";
    for (int i=0;i<v->size;i++) v->words[i].selected=*spec=='!';
    const char *p=spec;
    for (;;) {
        int keep=*p!='!';
        if (!keep) p++;
        int n=strcspn(p,",");
        if (!n || n>=64) goto bad;
        char term[64];
        memcpy(term,p,n); term[n]=0;
        int a,b;
        if (group_range(term,&a,&b)) {
            for (int i=0;i<v->size;i++) {
                Word *w=v->words+i;
                if (w->group>=a && w->group<=b) w->selected=keep;
            }
        } else {
            const char *s=!strncmp(term,"id:",3) ? term+3 : term;
            char *end;
            if (*s<'0' || *s>'9') goto bad;
            long lo=strtol(s,&end,10),hi=lo;
            if (*end=='-' && end[1]>='0' && end[1]<='9') hi=strtol(end+1,&end,10);
            if (*end || hi<lo || hi>=v->size) goto bad;
            for (int i=lo;i<=hi;i++) v->words[i].selected=keep;
        }
        p+=n;
        if (!*p) break;
        p++;
    }
    for (int i=0;i<v->size;i++) {
        Word *w=v->words+i;
        if (!w->spelling) w->selected=0;
        else if (w->kind) w->selected=1;
    }
    return 0;
bad:
    fprintf(stderr,"Invalid vocabulary selection '%s'. Use IDs 0-%d, ranges or groups from cfllm help inspect.\n",
            spec,v->size-1);
    return 1;
}

void print_word(const Word *w) {
    quote_output(stdout,w->text,strlen(w->text));
}

static int listing(const Vocabulary *v,int special,int summary,int limit) {
    int counts[GROUPS]={0},total=0,n=0;
    for (int i=0;i<v->size;i++) {
        const Word *w=v->words+i;
        if (!w->selected || (special && !w->kind)) continue;
        counts[w->group]++;
        total++;
    }
    if (!total) { fprintf(stderr,"No matching tokenizer entries\n"); return 1; }
    if (cli_json) printf("{\"count\":%d,\"protected\":%d,\"%s\":[",total,counts[SPECIAL],summary ? "groups" : "tokens");
    if (summary) {
        if (!cli_json) printf("%-13s %8s %7s  %s\n","SCRIPT","TOKENS","SHARE","EXAMPLES");
        for (int g=0;g<GROUPS;g++) if (counts[g]) {
            if (cli_json) printf("%s{\"group\":\"%s\",\"count\":%d,\"examples\":[",n ? "," : "",groups[g],counts[g]);
            else printf("%-13s %8d %6.2f%% ",groups[g],counts[g],100.0*counts[g]/total);
            int k=0;
            for (int i=0;i<v->size && k<(limit ? limit : 4);i++) {
                const Word *w=v->words+i;
                if (!w->selected || w->group!=g) continue;
                if (cli_json) printf("%s{\"id\":%d,\"text\":",k ? "," : "",i);
                else printf(" %d=",i);
                print_word(w);
                if (cli_json) putchar('}');
                k++;
            }
            if (cli_json) fputs("]}",stdout);
            else putchar('\n');
            n++;
        }
    } else {
        if (!cli_json && !special) printf("%7s  %-13s %-13s %s\n","ID","SCRIPT","TYPE","TEXT");
        for (int i=0;i<v->size && (!limit || n<limit);i++) {
            const Word *w=v->words+i;
            if (!w->selected || (special && !w->kind)) continue;
            const char *kind=w->kind ? w->kind : "text";
            if (cli_json) printf("%s{\"id\":%d,\"group\":\"%s\",\"type\":\"%s\",\"text\":",
                                 n ? "," : "",i,groups[w->group],kind);
            else if (special) printf("%d\t%s\t",i,kind);
            else printf("%7d  %-13s %-13s ",i,groups[w->group],kind);
            print_word(w);
            if (cli_json) {
                fputs(",\"spelling\":",stdout);
                quote_output(stdout,w->spelling,strlen(w->spelling));
                fputs(",\"roles\":[",stdout);
            }
            int roles=0;
            for (int k=0;k<v->named;k++) if (v->ids[k]==i) {
                if (cli_json) printf("%s\"%s\"",roles++ ? "," : "",v->names[k]);
                else printf("\t%s",v->names[k]);
            }
            if (cli_json) fputs("]}",stdout);
            else putchar('\n');
            n++;
        }
        if (!special && !cli_json) printf("Showing %d of %d tokens (%d protected)\n",n,total,counts[SPECIAL]);
    }
    if (cli_json) puts("]}");
    return ferror(stdout)!=0;
}

int inspect_vocab(int argc,char **argv) {
    const char *source=NULL,*spec=NULL,*extra=NULL;
    int special=0,summary=0,vocab=0,limit=0;
    for (int i=2;i<argc;i++) {
        const char *s=argv[i];
        if (!strcmp(s,"--special") || !strcmp(s,"--special-tokens")) special=1;
        else if (!strcmp(s,"--languages") || !strcmp(s,"--groups")) summary=1;
        else if (!strcmp(s,"--vocab")) {
            if (vocab++) goto usage;
            if (source && i+1<argc && argv[i+1][0]!='-' && !spec) spec=argv[++i];
        } else if (!strcmp(s,"--tokens") && !spec && i+1<argc) spec=argv[++i];
        else if (!strcmp(s,"--limit") && !limit && i+1<argc) {
            char *end;
            long k=strtol(argv[++i],&end,10);
            if (*end || k<=0 || k>1000000) goto usage;
            limit=k;
        } else if (!source && !strcmp(s,"qwen3") && i+1<argc) source=argv[++i];
        else if (!source && *s!='-') source=s;
        else if (vocab && !spec && !extra && *s!='-') extra=s;
        else goto usage;
    }
    if (extra) { spec=source; source=extra; }
    if (!source || (special && (summary || spec || vocab))) goto usage;
    Vocabulary v={0};
    int bad=vocabulary_load(&v,source) || vocabulary_select(&v,spec) || listing(&v,special,summary,limit);
    vocabulary_free(&v);
    return bad;
usage:
    return cli_usage("inspect");
}

// One local model per process. Preserve its input tokenizer and numerical
// IDs. Leave unused padding rows masked even if the head is wider than
// the last token named in tokenizer_config.json.
int vocabulary_filter(const char *source,const char *spec,int snapshot) {
    return vocabulary_filter_caps(source,spec,snapshot,0);
}

int vocabulary_filter_caps(const char *source,const char *spec,int snapshot,int disabled) {
    Vocabulary v={0};
    int bad=vocabulary_load(&v,source) || vocabulary_select(&v,spec);
    if (!bad) {
        unsigned char *mask=calloc(1048576,1);
        int selected=0,protected=0;
        if (!mask) bad=1;
        else {
            for (int i=0;i<v.size;i++) {
                // Only an explicit capability exclusion can suppress its
                // output markers. Preserve named BOS, EOS and padding IDs.
                mask[i]=v.words[i].selected;
                if (disabled && (disabled & (1<<capability_marker(v.words+i)))) {
                    mask[i]=0;
                    for (int k=0;k<v.named;k++) if (v.ids[k]==i) mask[i]=1;
                }
                selected+=mask[i];
                protected+=mask[i] && v.words[i].kind!=NULL;
            }
            if (!selected) {
                fprintf(stderr,"Empty vocabulary selection\n");
                free(mask);
                bad=1;
            } else {
                if (!quiet) fprintf(stderr,"Output selection: %d IDs including %d protected tokens. Answers can change.\n",
                                    selected,protected);
                if (snapshot) q_output_allowed=mask;
                else output_allowed=mask;
            }
        }
    }
    vocabulary_free(&v);
    return bad;
}
