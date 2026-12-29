#include "../src/prediction.h"
#include "../src/timing.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static int timing(void) {
    BenchStats stats={0};
    bench_stats=&stats;
    bench_verified(120,74,40,32,1,1.5,2);
    GenerationTiming *t=&stats.timing;
    if (stats.generated!=40 || t->prompt_n!=46 || t->predicted_n!=8 ||
        t->prompt_ms!=500 || t->predicted_per_second!=16) return 1;
    // Prefill also verified the stop. There is no separate token rate.
    bench_verified(16,0,8,9,1,2,2);
    if (stats.generated!=8 || t->predicted_n || t->predicted_ms || t->predicted_per_second) return 1;
    bench_verify(&stats,63,64,61,17);
    if (stats.proposed!=63 || stats.accepted!=60 || stats.widths[64].calls!=1 ||
        stats.widths[64].useful!=61 || stats.widths[64].skipped || stats.widths[64].us!=17) return 1;
    bench_tokens(12,9,1,2,3);
    bench_stats=NULL;
    return t->predicted_n!=8 || t->predicted_per_second!=8;
}

static int check_lookup(void) {
    CfLookup d;
    Sampling s={0};
    int history[]={10,11,12,13};
    unsetenv("CFLLM_NO_DRAFT");
    for (int room=1;room<=10;room++) {
        cf_lookup_init(&d,&s,32);
        int rows=cf_lookup_plan(&d,history,4,room,32,-1,-1);
        if (rows!=(room>8 ? 8 : room)) return 1;
        if (rows==1) continue;
        for (int i=0;i<rows;i++) {
            if (d.ids[i]!=13+i) return 1;
            d.ready[i]=14+i;
        }
        d.ready[1]=27;
        BenchStats stats={0};
        bench_stats=&stats;
        if (cf_lookup_commit(&d,rows,-1,-1)!=2 || cf_lookup_take(&d)!=14 ||
            cf_lookup_take(&d)!=27 || cf_lookup_take(&d)!=-1) return 1;
        bench_stats=NULL;
        if (stats.proposed!=rows-1 || stats.accepted!=1 || stats.widths[rows].useful!=2) return 1;
    }
    for (int i=0;i<8;i++) if (cf_lookup_plan(&d,history,4,8,32,-1,-1)!=1) return 1;
    if (cf_lookup_plan(&d,history,4,8,32,14,-1)!=1 ||
        cf_lookup_plan(&d,history,4,8,32,-1,15)!=2 ||
        cf_lookup_plan(&d,history,4,8,16,-1,-1)!=3) return 1;
    int weak[]={21,27,41,97,21,27};
    if (cf_lookup_plan(&d,weak,6,8,128,-1,-1)!=1) return 1;
    d.ready[0]=14;
    cf_lookup_commit(&d,3,14,-1);
    s.temperature=0.7;
    cf_lookup_init(&d,&s,4);
    if (d.width || cf_lookup_take(&d)!=-1) return 1;
    cf_lookup_init_scored(&d,&s,4);
    if (d.width!=4) return 1;
    s.top_k=1;
    cf_lookup_init(&d,&s,4);
    if (d.width!=4) return 1;
    s.guide=(struct Guide *)&d;
    cf_lookup_init(&d,&s,4);
    if (d.width) return 1;
    cf_lookup_init_scored(&d,&s,4);
    if (d.width) return 1;
    s.guide=NULL;
    setenv("CFLLM_NO_DRAFT","1",1);
    cf_lookup_init(&d,&s,4);
    unsetenv("CFLLM_NO_DRAFT");
    return d.width!=0;
}

static int check_learning(CfMemory *m) {
    CfLookup d;
    Sampling s={0};
    int ids[]={31,4,9,13,26,17,22,12,5,0,1,7,9,11};
    cf_lookup_init(&d,&s,8);
    cf_lookup_begin(&d,m,ids,8);
    for (int i=8;i<14;i++) cf_lookup_emit(&d,ids[i]);
    // A disconnected request never becomes training data.
    cf_lookup_init(&d,&s,8);
    cf_lookup_begin(&d,m,ids,8);
    cf_lookup_plan(&d,ids,9,8,32,-1,-1);
    if (d.learned) return 1;
    for (int i=8;i<14;i++) cf_lookup_emit(&d,ids[i]);
    cf_lookup_finish(&d);
    cf_lookup_init(&d,&s,8);
    cf_lookup_begin(&d,m,ids,8);
    if (cf_lookup_plan(&d,ids,9,8,32,-1,-1)!=6 || !d.learned) return 1;
    for (int i=0;i<6;i++) if (d.ids[i]!=ids[8+i]) return 1;
    // IDs 0 and 1 are valid in some vocabularies. Respect the active
    // model's stops, vocabulary and remaining token budget.
    if (cf_lookup_plan(&d,ids,9,8,32,1,-1)!=2 ||
        cf_lookup_plan(&d,ids,9,8,7,-1,-1)!=3 ||
        cf_lookup_plan(&d,ids,9,2,32,-1,-1)!=2 ||
        cf_lookup_plan(&d,ids,9,8,32,-1,9)!=4) return 1;
    d.ready[0]=0;
    d.ready[1]=27;
    if (cf_lookup_commit(&d,4,-1,-1)!=2 || cf_lookup_take(&d)!=0 ||
        cf_lookup_take(&d)!=27 || cf_lookup_take(&d)!=-1) return 1;
    s.temperature=1;
    cf_lookup_init(&d,&s,8);
    cf_lookup_begin(&d,m,ids,8);
    if (d.memory || cf_lookup_plan(&d,ids,9,8,32,-1,-1)!=1) return 1;
    cf_lookup_init_scored(&d,&s,8);
    cf_lookup_begin(&d,m,ids,8);
    if (d.memory || d.width!=8) return 1;
    return 0;
}

static int check_seed(void) {
    int ids[]={31,4,9,13,26,17,22,12,5,0,1,7};
    CfMemory *m=cf_memory_open(0);
    if (!m) return 1;
    cf_memory_seed(m,ids,8,4);
    Sampling s={0};
    for (int i=0;i<2;i++) {
        CfLookup d;
        cf_lookup_init(&d,&s,8);
        cf_lookup_begin(&d,m,ids,8);
        if (cf_lookup_plan(&d,ids,9,8,32,-1,-1)!=4 || !d.learned || d.ids[1]!=0) return 1;
        // A contradictory live reply must not modify the seed.
        cf_lookup_emit(&d,5);
        cf_lookup_emit(&d,11);
        cf_lookup_finish(&d);
    }
    int longer[48];
    for (int i=0;i<48;i++) longer[i]=i+100;
    cf_memory_seed(m,longer,8,40);
    for (int width=2;width<=40;width++) {
        CfLookup d;
        cf_lookup_init(&d,&s,width);
        cf_lookup_begin(&d,m,longer,8);
        int expected=width>32 ? 32 : width;
        if (cf_lookup_plan(&d,longer,9,40,256,-1,-1)!=expected || !d.learned ||
            d.ids[expected-1]!=longer[8+expected-1]) return 1;
        if (cf_lookup_plan(&d,longer,9,2,256,-1,-1)!=2) return 1;
    }
    // Import more than one window without an intervening prediction.
    // The old answer must be gone even though its suffix is identical.
    ids[9]=29;
    for (int i=0;i<CF_EXAMPLES;i++) cf_memory_seed(m,ids,8,4);
    CfLookup d;
    cf_lookup_init(&d,&s,8);
    cf_lookup_begin(&d,m,ids,8);
    if (cf_lookup_plan(&d,ids,9,8,32,-1,-1)!=4 || !d.learned || d.ids[1]!=29) return 1;
    // A wide learned tile must not enlarge the backend's ordinary
    // prompt-only guesses when a different request has no learned match.
    int other[]={10,11,12,13};
    cf_lookup_init(&d,&s,4);
    cf_lookup_begin(&d,m,other,4);
    d.width=CF_LEARN_ROWS;
    if (cf_lookup_plan(&d,other,4,32,128,-1,-1)!=4 || d.learned) return 1;
    cf_memory_close(m);
    return 0;
}

static int literal(const void *tokenizer,const int *ids,int n,int *out,int capacity,int lower) {
    if (n>capacity) return 0;
    for (int i=0;i<n;i++) out[i]=lower && ids[i]>=65 && ids[i]<=90 ? ids[i]+32 : ids[i];
    return n;
}

static int check_copy(void) {
    int e[]={1,2,3,4,5,6,7,8,90,11,12,13,14,15,16,17,18,40,90,41};
    int q[]={1,2,3,4,5,6,7,8,22,23,11,12,13,14,15,16,17,18,40,22,23,41};
    int span[4];
    if (cf_copy_spans(e,17,e,17,span,1)!=-1 ||
        cf_copy_spans(e,17,q,18,span,1)!=1 || span[0]!=8 || span[1]!=1 ||
        span[2]!=8 || span[3]!=2 || cf_copy_spans(e,16,q,17,span,1)!=0) return 1;
    CfMemory *m=cf_memory_open(0);
    if (!m) return 1;
    CfLookup d;
    Sampling s={0};
    for (int i=0;i<4;i++) {
        if (i==2) e[8]=e[18]=91;
        if (i==3) { e[8]=e[18]=92; e[19]=99; }
        cf_memory_seed(m,e,17,3);
        cf_lookup_init(&d,&s,32);
        cf_lookup_begin(&d,m,q,18);
        CfToolFormat f={40,41,literal,NULL};
        cf_lookup_copy(&d,q,18,&f);
        // Two distinct sources must agree. Neither duplicates nor a
        // third example with a different ending qualify.
        if (d.copy.count!=(i==2 ? 4 : 0)) return 1;
        if (i==2) {
            if (cf_lookup_plan(&d,q,18,32,128,-1,-1)!=5 || !d.learned ||
                d.ids[1]!=40 || d.ids[2]!=22 || d.ids[3]!=23 || d.ids[4]!=41) return 1;
            if (cf_lookup_plan(&d,q,19,3,128,-1,-1)!=3 || d.ids[1]!=22) return 1;
            q[18]=42;
            if (cf_lookup_plan(&d,q,19,3,128,-1,-1)!=1) return 1;
            q[18]=40;
        }
    }
    cf_memory_close(m);

    // Copy an argument in the third tile. A corrected token anywhere
    // in the earlier tiles must invalidate the rest of the proposal.
    int long_prompt[17+CF_TOOL_TOKENS];
    memcpy(long_prompt,e,17*sizeof(int));
    int *call=long_prompt+17;
    for (int i=0;i<CF_TOOL_TOKENS;i++) call[i]=100+i;
    call[0]=40;
    call[CF_TOOL_TOKENS-1]=41;
    m=cf_memory_open(0);
    if (!m) return 1;
    for (int i=0;i<2;i++) {
        long_prompt[8]=call[75]=90+i;
        cf_memory_seed(m,long_prompt,17,CF_TOOL_TOKENS);
    }
    CfToolFormat f={40,41,literal,NULL};
    long_prompt[8]=call[75]=33;
    cf_lookup_init(&d,&s,32);
    cf_lookup_begin(&d,m,long_prompt,17);
    cf_lookup_copy(&d,long_prompt,17,&f);
    if (d.copy.count!=CF_TOOL_TOKENS || memcmp(d.copy.ids,call,CF_TOOL_TOKENS*sizeof(int)) ||
        cf_lookup_plan(&d,long_prompt,17+64,32,256,-1,-1)!=32 || d.ids[12]!=33) return 1;
    call[1]=0;
    if (cf_copy_extend(&d.copy,long_prompt,17+64,d.ids,32)) return 1;
    // The value would expand a full call beyond its proposal storage.
    cf_lookup_copy(&d,q,18,&f);
    if (d.copy.count) return 1;
    cf_memory_close(m);
    return 0;
}

static int word(const void *ctx,int id) { return id>=60; }

static int check_code(void) {
    if (cf_code_part(" src")!=2 || cf_code_part("/models")!=1 || cf_code_part("_new")!=1 ||
        cf_code_part(".chpl")!=1 || cf_code_part("3")!=1 || cf_code_part(" ") ||
        cf_code_part("\n") || cf_code_part("\"") || cf_code_part("<tool_call>")) return 1;
    // The old identifier is a prefix of the new one. It must match
    // only the independent old_string field in each observed reply.
    int old[]={1,2,3,4,5,6,7,8,90,91,9,10,90,91,92,11,12,13,14,15,16,17,18,
               40,90,91,42,90,91,92,41};
    int now[]={1,2,3,4,5,6,7,8,90,93,9,10,90,94,93,11,12,13,14,15,16,17,18};
    int expected[]={40,90,93,42,90,94,93,41};
    int parts[23],spans[8];
    for (int i=0;i<23;i++) parts[i]=word(NULL,old[i]);
    if (cf_code_spans(old,parts,23,now,parts,23,spans,1) ||
        cf_code_spans(old,parts,23,now,parts,23,spans,2)!=2 ||
        spans[0]!=12 || spans[1]!=3 || spans[4]!=8 || spans[5]!=2 ||
        cf_code_spans(old,parts,22,now,parts,22,spans,2) ||
        cf_code_spans(old,parts,23,old,parts,23,spans,2)!=-1) return 1;
    CfReplay *r=calloc(1,sizeof(CfReplay));
    if (!r) return 1;
    CfCopyDraft d={0};
    CfToolFormat f={40,41,literal,NULL,word};
    for (int i=0;i<2;i++) {
        old[9]=old[13]=old[25]=old[28]=91+i;
        cf_replay_append(r,old,23,8);
        cf_tool_copy(&d,r,now,23,&f,0);
        if (d.count!=8*i || (i && memcmp(d.ids,expected,sizeof(expected)))) return 1;
    }
    // A longer path changes the old_string width without changing
    // the surrounding delimiters. Reject an unanchored prefix.
    int path[48];
    memcpy(path,now,8*sizeof(int));
    for (int i=8;i<26;i++) path[i]=77;
    memcpy(path+26,now+10,13*sizeof(int));
    cf_tool_copy(&d,r,path,39,&f,0);
    if (d.count!=24 || d.ids[0]!=40 || d.ids[18]!=77 || d.ids[19]!=42 || d.ids[23]!=41) return 1;
    cf_tool_copy(&d,r,path+1,38,&f,0);
    if (d.count) return 1;
    free(r);
    return 0;
}

static int check_fields(void) {
    // Change a name to two tokens, a number to another number and an
    // uppercase unit to a lowercase argument. The reply reorders them.
    int old[]={1,2,3,4,5,6,7,8,90,11,12,13,33,15,16,67,17,18,19,20,21,22,23,24,
               40,99,42,90,43,33,41};
    int now[]={1,2,3,4,5,6,7,8,55,56,11,12,13,34,15,16,70,17,18,19,20,21,22,23,24};
    int span[13]={0};
    span[12]=333;
    if (cf_copy_spans(old,24,now,25,span,2) || cf_copy_spans(old,24,now,25,span,3)!=3 ||
        span[12]!=333 || span[0]!=15 || span[4]!=12 || span[8]!=8 || span[11]!=2) return 1;
    CfReplay *r=calloc(1,sizeof(CfReplay));
    if (!r) return 1;
    CfCopyDraft d={0};
    CfToolFormat f={40,41,literal,NULL};
    cf_replay_append(r,old,24,7);
    old[8]=old[27]=91;
    cf_replay_append(r,old,24,7);
    cf_tool_copy(&d,r,now,25,&f,0);
    int expected[]={40,102,42,55,56,43,34,41};
    if (d.count!=8 || memcmp(d.ids,expected,sizeof(expected))) return 1;
    // The replacement cannot recursively consume another replacement.
    now[8]=33;
    cf_tool_copy(&d,r,now,25,&f,0);
    if (d.count!=8 || d.ids[3]!=33 || d.ids[6]!=34) return 1;
    // The observed number occurs twice in the reply.
    r->examples[1].ids[26]=33;
    cf_tool_copy(&d,r,now,25,&f,0);
    if (d.count) return 1;
    // Two changes target the same token in the observed call.
    r->examples[1].ids[26]=42;
    r->examples[1].ids[12]=91;
    cf_tool_copy(&d,r,now,25,&f,0);
    if (d.count) return 1;
    free(r);
    return 0;
}

static int encode_text(const void *tok,const char *text,int *ids,int cap) {
    int n=strlen(text);
    if (n>cap) return -1;
    for (int i=0;i<n;i++) ids[i]=(unsigned char)text[i];
    return n;
}

static int check_edits(void) {
    // Strings are JSON-escaped. The proposed output is ordinary text.
    const char *cases[][2]={
        {"Change 1e-6 to 0.02 in this code.\\n\\ns = 1e-6\\nreturn s","s = 0.02\nreturn s"},
        {"Please rename `get` to `getRow`.\\n\\n```c\\nint get() {\\n}\\n```","int getRow() {\n}"},
        {"Replace 'red fox' with 'green dog'.\\n\\nx = red fox\\nreturn x","x = green dog\nreturn x"},
        {"Explain red to green.\\n\\nred\\nfox",NULL},
        {"Change red to green.\\n\\nred\\nred",NULL},
        {"Change red to green.\\n\\nredraw()\\nreturn",NULL},
        {"Change red to green.\\n\\ninfrared\\nfox",NULL},
        {"Replace red with green.\\n\\nred",NULL},
        {"Replace red with green.\\n\\n```c\\nred\\nfox\\n```\\nexcept here",NULL},
        {"Rename foo to bar.\\n\\n```\\nfoo\\nfox",NULL},
        {"Change 'foo to abc.\\n\\nfoo\\nfox",NULL},
        {"Change foo to foo.\\n\\nfoo\\nfox",NULL}
    };
    for (int i=0;i<sizeof(cases)/sizeof(*cases);i++) {
        char json[512];
        snprintf(json,sizeof(json),"{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}",cases[i][0]);
        CfCopyDraft d={0};
        cf_predict_text(&d,3,NULL,json,encode_text,NULL,0);
        const char *want=cases[i][1];
        if (d.count!=(want ? strlen(want) : 0)) return 1;
        for (int k=0;k<d.count;k++) if (d.ids[k]!=want[k]) return 1;
    }
    CfCopyDraft d={0};
    cf_predict_text(&d,3,NULL,"{\"messages\":[{\"role\":\"user\",\"content\":"
                    "\"Rename foo to bar.\\n\\nfoo\\nend\"},{\"role\":\"assistant\",\"content\":\"ok\"}]}",
                    encode_text,NULL,0);
    return d.count!=0;
}

static int check_prediction(void) {
    const char *invalid[]={
        "{}", "bad prediction", "{\"prediction\":null}",
        "{\"prediction\":{\"type\":\"content\",\"content\":{}}}",
        "{\"prediction\":{\"type\":\"content\",\"content\":\"hi\"}}",
        "{\"prediction\":{\"type\":\"tool\",\"content\":\"ignore\"}}"};
    CfCopyDraft d={0};
    for (int i=0;i<sizeof(invalid)/sizeof(*invalid);i++) {
        cf_predict_text(&d,3,NULL,invalid[i],encode_text,NULL,0);
        if (d.count) return 1;
    }
    char long_json[8500],text[8200];
    memset(text,'a',sizeof(text));
    for (int n=8199;n>=CF_COPY_TOKENS;n=n>CF_COPY_TOKENS+1 ? CF_COPY_TOKENS+1 : n-1) {
        text[n]=0;
        snprintf(long_json,sizeof(long_json),"{\"prediction\":{\"type\":\"content\",\"content\":\"%s\"}}",text);
        cf_predict_text(&d,3,NULL,long_json,encode_text,NULL,0);
        if (d.count!=(n>CF_COPY_TOKENS ? 0 : n)) return 1;
    }
    const char *body="{\"prediction\":{\"type\":\"content\",\"content\":\"a\\nbc\"}}";
    Json j;
    if (!json_parse(&j,body)) return 1;
    cf_predict_text(&d,3,&j,NULL,encode_text,NULL,0);
    if (d.count!=CF_COPY_TOKENS) return 1;
    d.count=0;
    cf_predict_text(&d,3,&j,NULL,encode_text,NULL,0);
    json_free(&j);
    int history[]={7,8,9,'a','\n','X'};
    int out[5]={0};
    if (d.start!=3 || d.count!=4 || cf_copy_extend(&d,history,3,out,1)!=1 ||
        out[0]!='a' || out[1] || cf_copy_extend(&d,history,5,out,4)!=2 ||
        out[0]!='b' || out[1]!='c' || cf_copy_extend(&d,history,6,out,4)) return 1;
    return 0;
}

static int check_source(void) {
    // All copies of an anchor must agree. Keep the three common IDs,
    // never either conflicting suffix or an ID beyond the prompt.
    int ids[]={10,11,12,13,14,15,16,19,10,11,12,13,14,15,16,17,10,11,12,13};
    int out[8]={0};
    if (cf_source_draft(ids,16,20,out,8)!=3 || memcmp(out,ids+4,3*sizeof(int)) || out[3] ||
        cf_source_draft(ids,16,20,out,2) || cf_source_draft(ids,16,19,out,8) ||
        cf_source_draft(ids,12,20,out,8)) return 1;
    ids[6]=77;
    if (cf_source_draft(ids,16,20,out,8)) return 1;
    ids[3]=78;
    if (cf_source_draft(ids,16,20,out,8)!=4 || memcmp(out,ids+12,4*sizeof(int)) ||
        cf_source_draft(ids,16,20,out,3)!=3) return 1;
    int far[5010]={0};
    memcpy(far,ids+8,8*sizeof(int));
    memcpy(far+5000,ids+8,4*sizeof(int));
    if (cf_source_draft(far,5000,5004,out,4)!=4 || memcmp(out,ids+12,4*sizeof(int))) return 1;
    for (int i=0;i<17;i++) memcpy(far+8*i,ids+8,8*sizeof(int));
    if (cf_source_draft(far,5000,5004,out,4)) return 1;
    // A previous wrong proposal normally suppresses speculation. Once
    // we rejoin the source, verify it and emit the target's correction.
    CfLookup d;
    Sampling s={0};
    CfMemory *m=cf_memory_open(0);
    if (!m) return 1;
    cf_lookup_init(&d,&s,32);
    cf_lookup_begin(&d,m,ids,16);
    d.delay=8;
    int rows=cf_lookup_plan(&d,ids,20,8,128,-1,-1);
    cf_memory_close(m);
    if (rows!=5 || d.learned || memcmp(d.ids,ids+11,5*sizeof(int))) return 1;
    d.ready[0]=14;
    d.ready[1]=99;
    return cf_lookup_commit(&d,rows,-1,-1)!=2 || cf_lookup_take(&d)!=14 ||
           cf_lookup_take(&d)!=99 || cf_lookup_take(&d)!=-1;
}

static int check_prefix(void) {
    // A wide prompt has the same FP32 tail, attention split and ring
    // limits as its original 32-row chunks, even after prefix reuse.
    for (int start=0;start<4096;start++) {
        for (int remaining=1;remaining<=129;remaining++) {
            int n=cf_g4_batch(start,remaining,32,1024);
            if (n<1 || n>64 || n>remaining || start%1024+n>1024 ||
                n==33 || (n<remaining && n%32 && (start+n)%1024)) return 1;
        }
    }
    int prior[128]={0},current[128]={0};
    for (int i=0;i<128;i++) {
        current[i]=1;
        if (cf_fit_prefix(prior,128,current,128,32)!=i/32*32 ||
            cf_fit_prefix(prior,i,current,128,32)!=i/32*32) return 1;
        current[i]=0;
    }
    if (cf_fit_prefix(prior,128,current,128,32)!=128 ||
        cf_fit_prefix(prior,128,current,31,32)) return 1;
    if (cf_g4_batch(0,64,32,1024)!=64 || cf_g4_batch(32,34,32,1024)!=34 ||
        cf_g4_batch(992,64,32,1024)!=32 || cf_g4_batch(64,33,32,1024)!=32) return 1;
    if (cf_g4_prefix(90,123,122,32,1024)!=90 || cf_g4_prefix(1020,1031,1030,32,1024)!=992 ||
        cf_g4_prefix(59,70,70,32,2048)!=59 || cf_g4_prefix(69,70,70,32,2048)!=68 ||
        cf_g4_prefix(65,65,70,32,2048)!=64 || cf_g4_prefix(60,70,65,32,2048)!=32 ||
        cf_g4_prefix(2047,2050,2050,32,2048)!=2016) return 1;
    for (int n=1;n<2112;n++) {
        for (int same=0;same<n;same++) {
            int k=cf_g4_prefix(same,n,n,32,2048);
            if (k<same-same%32 || k>same || k>=n) return 1;
            if (k%32 && (n-k<2 || n-k>61 || n%32==1 || k/2048!=(n-1)/2048)) return 1;
        }
    }
    return 0;
}

static int check_fallback(void) {
    int committed=0;
    // Six tokens in the first four tiles, then a highly predictable run.
    int used[]={1,2,1,2,4,4,8,4};
    for (int i=0;i<8;i++)
        if (q_verify_fallback(0,1,i+1,used[i],&committed)) return 1;
    if (committed) return 1;
    // A borderline opening (12 in eight tiles) can recover. A later
    // window with only 11 commits must still fall back to serial.
    for (int i=0;i<16;i++) {
        int n=1+(i%8<(i<8 ? 4 : 3));
        if (q_verify_fallback(0,1,i+1,n,&committed)!=(i==15)) return 1;
    }
    if (committed) return 1;
    for (int mtp=0;mtp<=1;mtp++) {
        for (int packed=0;packed<=1;packed++) {
            int window=mtp || !packed ? 4 : 8;
            int limit=mtp ? 5 : packed ? 11 : 10;
            // The first window barely passes. The second stops at equality.
            for (int pass=0;pass<2;pass++) {
                int total=limit+1-pass;
                for (int i=1;i<=window;i++) {
                    int n=total/window+(i<=total%window);
                    int stop=q_verify_fallback(mtp,packed,pass*window+i,n,&committed);
                    if (stop!=(pass && i==window)) return 1;
                }
                if (committed) return 1;
            }
        }
    }
    return 0;
}

int main(void) {
    if (timing() || check_lookup() || check_seed() || check_copy() || check_code() || check_fields()) return 8;
    CfMemory *m=cf_memory_open(1);
    if (!m || check_learning(m)) return 9;
    cf_memory_close(m);
    if (check_fallback() || check_prefix() || check_source() || check_prediction() || check_edits()) return 6;
    if (cf_g4_window(8,8,8)!=12 || cf_g4_window(16,16,16)!=16 ||
        cf_g4_window(8,3,3)!=8 || cf_g4_window(16,16,6)!=12 ||
        cf_g4_window(8,8,1)!=4 || cf_g4_window(4,4,1)!=0) return 7;
    int tile[64];
    for (int i=0;i<64;i++) tile[i]=128+i;
    for (int n=1;n<=64;n++) {
        if (cf_g4_rows(tile,n-1,64,256)!=n || cf_g4_rows(tile,63,n,256)!=n) return 6;
        if (n<64) {
            int stop[]={-1,0,1,50,106,256};
            for (int j=0;j<6;j++) {
                tile[n]=stop[j];
                if (cf_g4_rows(tile,63,64,256)!=n) return 6;
            }
            tile[n]=128+n;
        }
    }
    int cost[9]={0};
    if (cf_draft_delay(cost,1,1,20000) || cost[1]!=20000) return 5;
    // 30 ms buys one prediction after a miss but two on a hit.
    if (cf_draft_delay(cost,2,1,30000)!=8 || cf_draft_delay(cost,2,1,30000)!=16) return 5;
    if (cf_draft_delay(cost,4,4,60000) || cf_draft_delay(cost,4,3,60000)) return 5;
    if (!cf_draft_delay(cost,2,2,30000) || cf_draft_delay(cost,2,2,30000)) return 5;
    if (cf_draft_delay(cost,1,1,2147483647) || cost[1]!=22500) return 5;
    if (cf_draft_delay(cost,8,1,2147483647)!=16 || cf_draft_delay(cost,9,1,1)) return 5;
    int target[9], draft[8], cases = 0;
    GreedyStep s;
    // Both stop markers terminate a tile even when guesses match.
    int ids[]={2,4,6,8};
    for (int i=0; i<4; i++) {
        if (cf_verified_rows(ids,ids,4,ids[i],-1)!=i+1 ||
            cf_verified_rows(ids,ids,4,-1,ids[i])!=i+1) return 1;
    }
    if (!greedy_step(draft,8,target,8,9,7,&s)) return 1;
    if (!greedy_step(draft,1,target,2,0,7,&s)) return 2;
    for (int n=0; n<=8; n++) {
        for (int mismatch=0; mismatch<=n; mismatch++) {
            for (int stop=0; stop<=n+1; stop++) {
                for (int remaining=1; remaining<=n+2; remaining++) {
                    for (int i=0; i<=n; i++) {
                        target[i] = i == stop ? 99 : i+10;
                        if (i<n) draft[i] = i == mismatch ? 77 : target[i];
                    }
                    if (greedy_step(draft,n,target,n+1,remaining,99,&s)) return 3;
                    int emit = mismatch+1;
                    if (emit > stop+1) emit = stop+1;
                    if (emit > remaining) emit = remaining;
                    int accepted = emit < mismatch ? emit : mismatch;
                    if (s.accepted != accepted || s.discard != n-accepted ||
                        s.emit != emit || s.finished != (emit == remaining || emit == stop+1)) {
                        printf("verify failed n=%d mismatch=%d eos=%d budget=%d\n",n,mismatch,stop,remaining);
                        return 4;
                    }
                    cases++;
                }
            }
        }
    }
    printf("Greedy verification passed %d cases\n",cases);
    return 0;
}
