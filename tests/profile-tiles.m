// Exercise eight rows in a separate process. Never select a candidate
// for serving based only on equal winners or a faster projection.
#define GPT_TILE 8
#import "../src/models/gptoss-metal.m"

enum { RUNS=7 };
static double now(void) { return NSProcessInfo.processInfo.systemUptime; }

static float reference[TILE][VOCAB], states[TILE][GPT_WIDTH];
static int input[TILE+1];

static int warm_prefix(int pos) {
    NSMutableArray *tokens=[NSMutableArray array];
    if (vocabulary()) return 1;
    for (int i=0;tokens.count<pos;i++) {
        NSString *s=[NSString stringWithFormat:@"\nfor (int i=0; i<%d; ++i) values[i] *= 0.5f;",i+1];
        if (encode(s,tokens)) return 1;
    }
    for (int i=0;i<pos;i+=4) {
        int ids[4], n=MIN(pos-i,4);
        for (int j=0;j<n;j++) ids[j]=[tokens[i+j] intValue];
        if (forward(ids,i,n,i+n==pos,input)) return 1;
    }
    for (int t=0;t<TILE;t++) {
        if (forward(input+t,pos+t,1,1,input+t+1)) return 1;
        memcpy(states[t],state.contents,sizeof(states[t]));
        memcpy(reference[t],logits.contents,sizeof(reference[t]));
    }
    return 0;
}

static int sample(int pos,const char *name,int width,int predict,int trial,BOOL strict) {
    int mismatch=0, changed=0, winnersChanged=0;
    float maxError=0;
    double elapsed=0;
    for (int t=0;t<TILE;t+=width) {
        int next[TILE];
        double start=now();
        if (forward(input+t,pos+t,width,predict ? width : 0,next)) return 1;
        elapsed+=now()-start;
        const float *out=state.contents;
        for (int j=0;j<width;j++) {
            mismatch+=memcmp(states[t+j],out+j*GPT_WIDTH,sizeof(states[0]))!=0;
            if (!predict) continue;
            winnersChanged+=next[j]!=input[t+j+1];
            const float *row=(const float *)logits.contents+j*VOCAB;
            if (!memcmp(row,reference[t+j],sizeof(reference[0]))) continue;
            for (int k=0;k<VOCAB;k++) {
                float error=fabsf(row[k]-reference[t+j][k]);
                if (!isfinite(error)) return 1;
                maxError=fmaxf(maxError,error);
                changed+=memcmp(row+k,reference[t+j]+k,sizeof(float))!=0;
            }
        }
    }
    printf("%d,%s,%s,%d,%.3f,%d,%d,%.9g,%d\n",trial,predict?"verify":"prefill",
        name,width,elapsed*1e3,mismatch,changed,maxError,winnersChanged);
    fflush(stdout);
    return strict && (mismatch || changed || winnersChanged);
}

int main(int argc,char **argv) {
    @autoreleasepool {
        context=2048;
        if (argc!=2 || setup(argv[1])) return 1;
        Pipeline q8=qkvBatch[8], out8=outBatch[8], vocab8=vocabBatch[8];
        NSError *error=nil;
        NSString *source=gpt_source(&error);
        if (!source || ![source containsString:@"// cf_simdgroup_matrix"]) {
            fprintf(stderr,"Rebuild gpt-batch.metal with CFabric matrix support\n");
            return 1;
        }
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.preprocessorMacros=@{@"CFABRIC_SIMDGROUP_MATRIX":@1};
        if (@available(macOS 14.0,*)) options.languageVersion=MTLLanguageVersion3_1;
        else return 1;
        id<MTLLibrary> matrix=[gpu newLibraryWithSource:source options:options error:&error];
        if (!matrix) { NSLog(@"%@",error); return 1; }
        Pipeline qb=pipeline(matrix,@"qkv_bias"), ob=pipeline(matrix,@"out_bias");
        Pipeline qm=make_pipeline(matrix,@"qkv_batch",8);
        Pipeline om=make_pipeline(matrix,@"out_batch",8);
        Pipeline vm=make_pipeline(matrix,@"vocab_batch",8);
        // All writes stay in the spare half of the 256-slot local ring.
        int pos=256;
        if (warm_prefix(pos)) return 1;
        puts("trial,pass,kernel,width,ms,state_rows_changed,logits_changed,max_error,winners_changed");
        for (int r=0;r<RUNS;r++) for (int j=0;j<6;j++) @autoreleasepool {
            int mode=(r+j)%6;
            BOOL mma=mode%3==2;
            qkvBias=mma ? qb : nil;
            outBias=mma ? ob : nil;
            qkvBatch[8]=mma ? qm : q8;
            outBatch[8]=mma ? om : out8;
            vocabBatch[8]=mma ? vm : vocab8;
            if (sample(pos,mma?"matrix":"vector",mode%3 ? 8 : 4,mode>=3,r,!mma)) return 1;
        }
    }
    return 0;
}
