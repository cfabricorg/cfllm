#ifndef CFLLM_CAPABILITIES_H
#define CFLLM_CAPABILITIES_H
#include "vocabulary.h"
int inspect_capabilities(int argc,char **argv);
int capability_id(const char *name);
const char *capability_name(int id);
int capability_marker(const Word *word);
#endif
