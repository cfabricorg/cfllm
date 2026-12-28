#ifndef CFLLM_TUNE_H
#define CFLLM_TUNE_H
int prepare_stories(const char *path);
int tune(int argc,char **argv);
int load_story_adapter(const char *path);
#endif
