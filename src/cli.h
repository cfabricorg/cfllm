#ifndef CFLLM_CLI_H
#define CFLLM_CLI_H
int json_text(int argc,char **argv,int (*run)(int,char **));
int cli_usage(const char *command);
int cli_help(const char *topic);
int cli_context(const char *s);
int cli_catalog(char *binary,const char *path,int port,int check);
int inference(int argc,char **argv);
int benchmark(int argc,char **argv);
int cli_cuda_major(void);
int cli_auto_device(int model,int automatic);
int cli_auto_threads(int threads,int workers);
#endif
