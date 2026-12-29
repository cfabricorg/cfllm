#ifndef CFLLM_DIGEST_H
#define CFLLM_DIGEST_H
#include "sha256.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static inline void sha_hex(CfPkgSha256 *s,char hex[65]) {
    unsigned char digest[32];
    cfpkg_sha256_final(s,digest);
    cfpkg_sha256_hex(digest,hex);
}

static inline void sha_text(const char *text,char hex[65]) {
    CfPkgSha256 s;
    cfpkg_sha256_init(&s);
    cfpkg_sha256_update(&s,text,strlen(text));
    sha_hex(&s,hex);
}

static inline int sha_stream(FILE *f,char hex[65],size_t limit) {
    CfPkgSha256 s;
    cfpkg_sha256_init(&s);
    unsigned char buf[65536];
    size_t n,total=0;
    while (!limit || total<limit) {
        size_t left=limit ? limit-total : sizeof(buf);
        n=fread(buf,1,left<sizeof(buf) ? left : sizeof(buf),f);
        if (!n) break;
        cfpkg_sha256_update(&s,buf,n);
        total+=n;
        if (!(total%1073741824) && isatty(2))
            fprintf(stderr,"  Hashed %zu GiB\n",total/1073741824);
    }
    sha_hex(&s,hex);
    return ferror(f) || (limit && total!=limit);
}
#endif
