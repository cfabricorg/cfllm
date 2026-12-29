// Independent scalar checks and an optional full-checkpoint CPU regression.
#include "../src/models/q3decode.c"
#include <stdio.h>
#include "../src/train/head.h"

static int projection(int width) {
    unsigned char w[3*Q3_FF/2],scale[3*Q3_FF/16];
    float x[2*Q3_FF],y[8]={0};
    Q3Linear a={w,scale,0.0625f,3,width};
    const double mag[]={0,0.5,1,1.5,2,3,4,6};
    for (int i=0;i<2*width;i++) x[i]=(i%13-6)*0.125f;
    for (int i=0;i<3*width/2;i++) w[i]=i*23+1;
    for (int i=0;i<3*width/16;i++) scale[i]=i%127;
    if (project(&a,x,y+1,2) || y[0]!=0 || y[7]!=0) return 1;
    float dy[]={1,0.5,-1,0.0625,-0.5,0.25};
    float dx[2*Q3_FF+2]={0};
    for (int j=1;j<=2*width;j++) dx[j]=0.5f;
    if (transpose(&a,NULL,dy,dx+1,2) || dx[0] || dx[2*width+1]) return 1;
    double expected[2*Q3_FF]={0};
    for (int i=0;i<6;i++) {
        double sum=0;
        for (int j=0;j<width;j++) {
            int k=(i%3)*width+j;
            int bits=(w[k/2]>>((k%2)*4))&15;
            int s=scale[k/16],e=s>>3;
            double f=e ? (1+(s&7)/8.0)*pow(2,e-7) : s/512.0;
            sum+=x[(i/3)*width+j]*(bits&8 ? -1 : 1)*mag[bits&7]*f*0.0625;
            expected[(i/3)*width+j]+=dy[i]*(bits&8 ? -1 : 1)*mag[bits&7]*f*0.0625;
        }
        if (fabs(sum-y[i+1])>0.001+fabs(sum)*0.00001) return 1;
    }
    for (int j=0;j<2*width;j++) if (!(fabs(dx[j+1]-0.5-expected[j])<1e-5)) return 1;
    scale[3*width/16-1]=127;
    return !project(&a,x,y+1,2) || !transpose(&a,NULL,dy,dx+1,2);
}

// A full tile has 32 strided destinations, split into unequal stripes
// on twelve workers. Check two four-row groups, the scalar tail, additions
// to nonzero gradients and the two guard elements.
static int stripes(void) {
    enum { rows=11, cols=Q3_D, n=Q3_TILE, size=n*cols+2 };
    unsigned char w[rows*cols/2],scale[rows*cols/16];
    Q3Linear a={w,scale,0.010344f,rows,cols};
    float dy[n*rows],row[cols];
    float *actual=malloc(2*size*sizeof(float));
    if (!actual) return 1;
    float *expected=actual+size;
    for (int i=0;i<rows*cols/2;i++) w[i]=i*23+1;
    for (int i=0;i<rows*cols/16;i++) scale[i]=i%127;
    for (int i=0;i<n*rows;i++) dy[i]=(i%13-6)*0.03f;
    for (int i=0;i<size;i++) actual[i]=expected[i]=(i%7-3)*0.02f;
    Job job={.w=&a};
    levels(&job);
    int bad=transpose(&a,NULL,dy,actual+1,n);
    for (int i=0;!bad && i<rows;i++) {
        bad=unpack(&job,i,0,cols,row);
        for (int j=0;j<n;j++) cf_q3_axpy(expected+1+j*cols,row,dy[j*rows+i],cols);
    }
    bad=bad || memcmp(actual,expected,size*sizeof(float));
    free(actual);
    return bad;
}

static int adapter_check(void) {
    float *weights=calloc(Q3_PAIR*2,sizeof(float));
    Q3Model model={0};
    Q3State *s=q3_state(&model,2);
    Q3Lora a={weights,2,Q3_LAYERS-1,1.5f};
    if (!weights || !s || q3_attach(s,&a)) return 1;
    weights[1]=0.5f;
    weights[2*Q3_D+2]=2;
    weights[4*Q3_D+1]=1;
    weights[6*Q3_D]=-2;
    float x[Q3_D]={0,2},q[Q3_D]={0},v[Q3_KV]={0};
    adapters(s,Q3_LAYERS-2,x,q,v,1);
    if (q[1] || v[0]) return 1;
    adapters(s,Q3_LAYERS-1,x,q,v,1);
    if (q[1]!=3 || v[0]!=-6) return 1;
    s->pos=1;
    if (!q3_attach(s,NULL)) return 1;
    q3_reset(s);
    a.rank=0;
    if (!q3_attach(s,&a) || q3_attach(s,NULL)) return 1;
    q3_free(s);
    free(weights);
    return 0;
}

static int rotation_check(void) {
    unsigned short qnorm[128],knorm[128];
    Q3Block b={0};
    b.qnorm=qnorm;
    b.knorm=knorm;
    Q3State *s=malloc(sizeof(*s));
    if (!s) return 1;
    for (int i=0;i<128;i++) {
        qnorm[i]=0x3e00+i*5;
        knorm[i]=0xbe00+i*3;
    }
    for (int i=0;i<128*Q3_TILE;i++) s->angles[i]=(i*73%419-209)*.0047f;
    int sizes[]={1,6,7,9,31,32};
    for (int t=0;t<sizeof(sizes)/sizeof(sizes[0]);t++) {
        int n=sizes[t],count=n*(Q3_D+Q3_KV);
        for (int i=0;i<count;i++) s->q[i]=s->gate[i]=(i*47%297-148)*.019f;
        rotate(s,&b,s->q,s->q+n*Q3_D,n);
        rotate(s,&b,NULL,s->gate+n*Q3_D,n);
        rotate(s,&b,s->gate,NULL,n);
        if (memcmp(s->q,s->gate,count*sizeof(float))) return 1;
        for (int i=0;i<count;i+=128) {
            float ref[128];
            int k=i>=n*Q3_D,row=k ? (i-n*Q3_D)/Q3_KV : i/Q3_D;
            for (int j=0;j<128;j++) ref[j]=((i+j)*47%297-148)*.019f;
            cf_q3_rms(ref,k ? knorm : qnorm,ref,128);
            cf_q3_rope(ref,s->angles+128*row);
            if (memcmp(s->q+i,ref,sizeof(ref))) return 1;
        }
    }
    free(s);
    return 0;
}

static int attention_check(void) {
    float q[128],k[3*1024]={0},v[3*1024]={0},y[128],scores[3]={0};
    for (int j=0;j<128;j++) {
        q[j]=1;
        k[j]=1;
        k[1024+j]=0.875f;
        v[j]=j;
        v[1024+j]=-j;
        v[2048+j]=1e20f;
    }
    cf_q3_attend(q,k,v,scores,y,2);
    double b=exp(-16.0/sqrt(128.0));
    for (int i=0;i<128;i++) if (fabs(y[i]-i*(1-b)/(1+b))>1e-4) return 1;
    return scores[2]!=0;
}

static int derivatives(void) {
    float q[128],k[3072]={0},v[3072]={0},dy[128],dq[128],dk[3072]={0},dv[3072]={0};
    float p[3]={0},dp[3]={0},x[128],angles[128],g[128],u[128],y[128];
    unsigned short w[128];
    double ss=0,dot=0;
    for (int j=0;j<128;j++) {
        x[j]=q[j]=g[j]=(j%19-9)*0.2f;
        w[j]=j%2 ? 0x4000 : 0x3f80;
        y[j]=dy[j]=u[j]=(j%7-3)*0.125f;
        ss+=(double)x[j]*x[j];
        dot+=(double)x[j]*dy[j]*(1+j%2);
        angles[j]=j<64 ? 0.6f : 0.8f;
        k[j]=1;
        k[1024+j]=0.5;
        v[j]=dy[j];
        v[1024+j]=-dy[j];
    }
    cf_q3_rms_grad(x,w,y,y,128);
    cf_q3_swiglu_grad(g,u,dy,128);
    double inv=1/sqrt(ss/128+1e-6);
    for (int j=0;j<128;j++) {
        double s=1/(1+exp(-x[j]));
        if (!(fabs(y[j]-inv*(dy[j]*(1+j%2)-x[j]*dot*inv*inv/128))<1e-6 &&
              fabs(g[j]-dy[j]*dy[j]*s*(1+x[j]*(1-s)))<1e-6 &&
              fabs(u[j]-dy[j]*x[j]*s)<1e-6)) return 1;
    }
    cf_q3_rope(x,angles);
    cf_q3_rope_grad(x,angles);
    cf_q3_axpy(x,q,-1,127);
    for (int j=0;j<127;j++) if (!(fabs(x[j])<1e-6)) return 2;
    if (!(fabs(x[127]-q[127])<1e-6)) return 2;
    double diff=0,norm=0;
    for (int j=0;j<128;j++) { diff+=0.5*q[j]; norm+=dy[j]*dy[j]; }
    double a=1/(1+exp(-diff/sqrt(128.0)));
    double ds=a*(1-a)*2*norm/sqrt(128.0);
    for (int r=0;r<2;r++) cf_q3_attend_grad(q,k,v,dy,dq,dk,dv,p,dp,2);
    for (int j=0;j<128;j++) {
        if (!(fabs(dq[j]-ds*0.5)<1e-5 && fabs(dk[j]-2*q[j]*ds)<1e-5 &&
              fabs(dk[1024+j]+2*q[j]*ds)<1e-5 && fabs(dv[j]-2*a*dy[j])<1e-5 &&
              fabs(dv[1024+j]-2*(1-a)*dy[j])<1e-5)) return 3;
    }
    for (int j=0;j<3072;j++) if ((j>=2048 || j%1024>=128) && (dk[j] || dv[j])) return 4;
    return p[2]!=0 || dp[2]!=0;
}

static int snapshot(const char *dir) {
    Q3Model m;
    if (q3_open(&m,dir)) return 1;
    int bad=1,ids[]={79,23,220,19},invalid[]={Q3_VOCAB};
    Q3State *s=q3_state(&m,4);
    float *scores=malloc(Q3_VOCAB*sizeof(float));
    const float *out;
    float last[Q3_D],reference[4*Q3_D];
    if (!s || !scores || q3_forward(s,ids,5) || q3_forward(s,invalid,1)) goto done;
    // Independent FP32 reference, raw UTF-8 prompt "p8 4".
    if (embed(s,ids,4)) goto done;
    norm(s->x,m.layers[0].input,s->h,4);
    if (project(&m.layers[0].q,s->h,s->q,4) ||
        fabs(s->q[3*Q3_D+3793]-0.8144697)>1e-5 || layer(s,0,4) ||
        fabs(s->x[3*Q3_D+1838]-5.813723)>1e-4) goto done;
    out=q3_forward(s,ids,4);
    if (!out || q3_forward(s,ids,1)) goto done;
    memcpy(reference,out,sizeof(reference));
    memcpy(last,out+3*Q3_D,sizeof(last));
    if (q3_head(&m,last,scores,1) || fabs(scores[13]-24.56074)>0.001 ||
        fabs(scores[672]-15.48305)>0.001) goto done;
    for (int i=0;i<Q3_VOCAB;i++) if (scores[i]>scores[13]) goto done;
    q3_reset(s);
    if (!q3_forward(s,ids,3) || q3_forward(s,invalid,1)) goto done;
    out=q3_forward(s,ids+3,1);
    if (!out || memcmp(last,out,sizeof(last))) goto done;
    // Include a divergent branch, a rewind over that branch, and a new
    // sequence. Only the last sequence should remain in the KV cache.
    q3_free(s);
    s=q3_state(&m,12);
    int mixed[]={79,23,220,19, 9,10, 23,220,19, 79,23,220};
    int pos[]={0,1,2,3, 1,2, 1,2,3, 0,1,2};
    int hole[]={0,2};
    if (!s || q3_forward_packed(s,mixed,hole,2) || q3_forward_packed(s,mixed,pos+1,1)) goto done;
    out=q3_forward_packed(s,mixed,pos,12);
    if (!out || s->pos!=3) goto done;
    for (int i=0;i<12;i++)
        if (i!=4 && i!=5 && memcmp(reference+pos[i]*Q3_D,out+i*Q3_D,sizeof(last))) goto done;
    out=q3_forward(s,ids+3,1);
    if (!out || memcmp(last,out,sizeof(last))) goto done;
    bad=0;
done:
    free(scores);
    q3_free(s);
    q3_close(&m);
    return bad;
}

static int activation_check(void) {
    enum { n=7, size=n*Q3_FF };
    static Q3State s;
    static float gate[size],up[size],dy[size];
    for (int grad=0;grad<2;grad++) {
        for (int i=0;i<size;i++) {
            s.gate[i]=gate[i]=(i%113-56)/16.0f;
            s.up[i]=up[i]=(i%73-36)/8.0f;
            dy[i]=(i%67-33)/16.0f;
        }
        activate(&s,grad ? dy : NULL,n);
        if (grad) cf_q3_swiglu_grad(gate,up,dy,size);
        else cf_swiglu(gate,up,size);
        if (memcmp(s.gate,gate,sizeof(gate)) || memcmp(s.up,up,sizeof(up))) return 1;
    }
    return 0;
}

// A tied peak must select the first ID before softmax overwrites it.
static int targets_check(void) {
    static float batch[3*Q3_VOCAB],one[Q3_VOCAB];
    int labels[]={3,4,Q3_VOCAB-1};
    for (int i=0;i<2;i++) batch[i*Q3_VOCAB+3]=batch[i*Q3_VOCAB+4]=3;
    batch[3*Q3_VOCAB-1]=5;
    Targets t={batch,labels,3,1};
    q_parallel(score_targets,&t);
    for (int i=0;i<3;i++) {
        memset(one,0,sizeof(one));
        if (i<2) one[3]=one[4]=3;
        else one[Q3_VOCAB-1]=5;
        double ref=cross_entropy(one,Q3_VOCAB,labels[i]);
        if (t.match[i]!=(i!=1) || t.loss[i]!=ref ||
            memcmp(batch+i*Q3_VOCAB,one,sizeof(one))) return 1;
    }
    return 0;
}

// Different vocabulary and feature dimensions, both with tails. Compare
// one full update with a serial sum of the per-token Chapel gradients.
static int head_check(void) {
    enum { rows=73,cols=29,n=17,params=(rows+cols)*HEAD_RANK };
    float x[n*cols],base[n*rows],scores[n*rows],w[params]={0},m[params]={0},v[params]={0};
    float grad[params]={0},serial[params]={0},weights[params],mean[params]={0},var[params]={0};
    int labels[n];
    for (int i=0;i<n*cols;i++) x[i]=(i%17-8)*.047f;
    for (int i=0;i<n*rows;i++) base[i]=(i%13-6)*.021f;
    for (int i=0;i<n;i++) labels[i]=(i*43)%rows;
    head_init(w,cols);
    for (int i=cols*HEAD_RANK;i<params;i++) w[i]=(i%7-3)*.035f;
    memcpy(weights,w,sizeof(w));
    HeadBatch job={rows,cols,n,labels,x,base,scores,grad,w,m,v};
    if (head_batch(&job,0,1) || memcmp(w,weights,sizeof(w))) return 1;
    for (int i=0;i<n;i++) {
        float logits[rows],z[HEAD_RANK];
        memcpy(logits,base+i*rows,sizeof(logits));
        cf_lora_add(x+i*cols,w,z,logits,rows,cols,HEAD_RANK);
        int best=0;
        for (int j=1;j<rows;j++) if (logits[j]>logits[best]) best=j;
        if (job.match[i]!=(best==labels[i]) || job.loss[i]!=cross_entropy(logits,rows,labels[i])) return 1;
        cf_lora_backward(x+i*cols,w,z,logits,serial,rows,cols,HEAD_RANK);
    }
    double sum=0;
    for (int i=0;i<params;i++) sum+=(double)serial[i]*serial[i];
    double norm=sqrt(sum);
    cf_adamw(weights,mean,var,serial,params,1.0/(norm>n ? norm : n),.001f,10,1000,.01f);
    memcpy(scores,base,sizeof(scores));
    job.frozen=NULL;
    if (head_batch(&job,1,1) || memcmp(w,weights,sizeof(w)) ||
        memcmp(m,mean,sizeof(m)) || memcmp(v,var,sizeof(v))) return 1;
    for (int i=0;i<params;i++) if (grad[i]!=0) return 1;
    job.n=HEAD_BATCH+1;
    if (!head_batch(&job,2,0)) return 1;
    job.n=1;
    labels[0]=rows;
    return !head_batch(&job,2,0);
}

static int fingerprint_check(void) {
    unsigned char data[517];
    for (int i=0;i<517;i++) data[i]=(i*73+11)%251;
    HeadId sums[32],h=HEAD_SEED;
    for (int k=0;k<2;k++) {
        int n=517-6*k;
        for (int i=0;i<16;i++) {
            HeadId part=HEAD_SEED;
            for (int j=n*i/16;j<n*(i+1)/16;j++) part=(part^data[j])*1099511628211ULL;
            sums[16*k+i]=part;
        }
        h=head_shard(h,data,n);
    }
    return h!=head_hash(HEAD_SEED,sums,sizeof(sums));
}

int main(int argc,char **argv) {
    if (fingerprint_check()) return 1;
    q_threads(12);
    if (fingerprint_check() || head_check()) { fprintf(stderr,"Head update failed\n"); return 1; }
    int rc=derivatives();
    if (rc) { fprintf(stderr,"Qwen3 derivative check %d failed\n",rc); return 1; }
    puts("RMSNorm, rotary, SwiGLU, scaled row and causal attention gradients passed");
    if (projection(16) || projection(Q3_D) || projection(Q3_FF) || stripes() ||
        rotation_check() || attention_check() || adapter_check() || activation_check() || targets_check()) return 1;
    puts("Qwen3 packed rows, invalid scales and causal attention passed");
    if (argc>1) {
        if (snapshot(argv[1])) return 1;
        puts("Qwen3 projection, first block, logits and split KV replay passed");
    }
    return 0;
}
