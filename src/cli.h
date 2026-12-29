#ifndef CFLLM_CLI_H
#define CFLLM_CLI_H
int cli_usage(const char *command);
int cli_help(const char *topic);
int inference(int argc,char **argv);
int benchmark(int argc,char **argv);
int inspect_special(const char *source);
#endif
