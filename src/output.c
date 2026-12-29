#include "output.h"
#include "cli.h"
#include <errno.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int cli_json;

void quote_output(FILE *out,const char *s,size_t n) {
    const unsigned char *p=(const unsigned char *)s;
    fputc('"',out);
    for (size_t i=0;i<n;i++) {
        unsigned c=p[i];
        if (c=='"' || c=='\\') fprintf(out,"\\%c",c);
        else if (c<32) fprintf(out,"\\u%04x",c);
        else if (c<128) fputc(c,out);
        else {
            int k=c<194 || c>244 ? 0 : c<224 ? 2 : c<240 ? 3 : 4;
            if (k>n-i) k=0;
            for (int j=1;j<k;j++) if ((p[i+j]&192)!=128) k=0;
            if (!k || (c==224 && p[i+1]<160) || (c==237 && p[i+1]>=160) ||
                (c==240 && p[i+1]<144) || (c==244 && p[i+1]>=144)) fputs("\\ufffd",out);
            else { fwrite(p+i,1,k,out); i+=k-1; }
        }
    }
    fputc('"',out);
}

// Legacy text commands can replace the process (e.g. Strata). Capture
// only stdout and let the caller see diagnostics on stderr as usual.
int json_text(int argc,char **argv,int (*run)(int,char **)) {
    FILE *f=tmpfile();
    if (!f) { perror("tmpfile"); return 1; }
    fflush(NULL);
    pid_t pid=fork();
    if (!pid) {
        if (dup2(fileno(f),1)<0) _exit(1);
        fclose(f);
        int rc=run(argc,argv);
        _exit(fflush(stdout) || ferror(stdout) ? 1 : rc);
    }
    int status;
    pid_t w=-1;
    if (pid>0) do w=waitpid(pid,&status,0); while (w<0 && errno==EINTR);
    int rc=pid>0 && w==pid && WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    if (fseek(f,0,SEEK_END)) { fclose(f); return 1; }
    long n=ftell(f);
    rewind(f);
    char *text=n<0 ? NULL : malloc(n+1);
    if (!text || fread(text,1,n,f)!=n) { free(text); fclose(f); return 1; }
    fclose(f);
    printf("{\"status\":%d,\"output\":",rc);
    quote_output(stdout,text,n);
    free(text);
    puts("}");
    return rc;
}
