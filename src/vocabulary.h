#ifndef CFLLM_VOCABULARY_H
#define CFLLM_VOCABULARY_H
typedef struct {
    char *text, *spelling;
    const char *kind; // Non-NULL for protected tokenizer entries.
    int group, selected;
} Word;

typedef struct {
    Word *words;
    int size, capacity, named;
    unsigned ids[64];
    char names[64][64];
} Vocabulary;

int vocabulary_load(Vocabulary *v,const char *source);
int vocabulary_target(Vocabulary *v,const char *source,char target[1024],int *disabled);
void vocabulary_free(Vocabulary *v);
int vocabulary_select(Vocabulary *v,const char *spec);
void vocabulary_help(void);
const char *word_group(int group);
int word_decode(Word *w,int byte_level,int fragment);
void print_word(const Word *w);
int vocabulary_filter(const char *source,const char *spec,int snapshot);
int vocabulary_filter_caps(const char *source,const char *spec,int snapshot,int disabled);
int inspect_vocab(int argc,char **argv);
#endif
