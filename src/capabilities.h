#ifndef CFLLM_CAPABILITIES_H
#define CFLLM_CAPABILITIES_H
#include "vocabulary.h"
enum { CAP_NONE, CAP_CHAT, CAP_TOOLS, CAP_THINK, CAP_FIM, CAP_IMAGE, CAP_VIDEO,
       CAP_VISION, CAP_AUDIO, CAP_VOICE, CAP_MTP, CAP_COUNT };
int capability_drops(const char *spec,int current);
int inspect_capabilities(int argc,char **argv);
int capability_id(const char *name);
const char *capability_name(int id);
int capability_marker(const Word *word);
#endif
