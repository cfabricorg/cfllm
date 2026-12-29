#include "../src/train/lora.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { Rows=7, Cols=5, Rank=3, Count=(Rows+Cols)*Rank, Target=4 };
static float x[Cols]={0.2f,-1,0.7f,0.3f,-0.6f};
static float base[Rows]={997,1000,998,996,999,998,999};

// Independent double-precision reference forms B*A before applying x.
static double reference(const float *w) {
    double sum=0, selected=0;
    for (int j=0;j<Rows;j++) {
        double y=base[j]-1000;
        for (int i=0;i<Cols;i++) {
            double update=0;
            for (int k=0;k<Rank;k++)
                update+=(double)w[Rank*Cols+j*Rank+k]*w[k*Cols+i];
            y+=update*x[i];
        }
        if (j==Target) selected=y;
        sum+=exp(y);
    }
    return log(sum)-selected;
}

static double linear(const float *w,const float *dy) {
    double sum=0;
    for (int j=0;j<Rows;j++)
        for (int i=0;i<Cols;i++)
            for (int k=0;k<Rank;k++)
                sum+=1.75*(double)w[Rank*Cols+j*Rank+k]*w[k*Cols+i]*x[i]*dy[j];
    return sum;
}

static int projection(void) {
    float w[Count],grad[Count]={0},dx[Cols],dy[Rows],z[Rank],y[Rows];
    for (int i=0;i<Count;i++) w[i]=(i%13-6)*0.07f;
    for (int i=0;i<Cols;i++) dx[i]=0.5;
    for (int i=0;i<Rows;i++) { dy[i]=(i-4)*0.15f; y[i]=1; }
    cf_lora_project(x,w,z,y,Rows,Cols,Rank,1.75f);
    double value=0;
    for (int i=0;i<Rows;i++) value+=(y[i]-1)*dy[i];
    if (!(fabs(value-linear(w,dy))<1e-6)) return 1;
    for (int i=0;i<2;i++) cf_lora_pullback(x,w,dy,grad,dx,Rows,Cols,Rank,1.75f);
    for (int i=0;i<Count+Cols;i++) {
        float *p=i<Count ? w+i : x+(i-Count);
        float saved=*p;
        *p=saved+0.001f;
        double plus=linear(w,dy);
        *p=saved-0.001f;
        double minus=linear(w,dy);
        *p=saved;
        double actual;
        if (i<Count) actual=grad[i];
        else actual=dx[i-Count]-0.5;
        if (!(fabs(actual-(plus-minus)/0.001)<0.00015)) return 1;
    }
    return 0;
}

// Cover the specialized ranks and the fallback with odd-width inputs.
static int wide_rows(int rank) {
    enum { R=13, C=35, MaxRank=33, Size=(C+R)*MaxRank };
    int K=rank, B=C*K, N=(C+R)*K;
    float a[C],w[Size],z[MaxRank],dy[R],grad[Size]={0},dw[Size]={0},dx[C]={0},y[R]={0};
    for (int i=0;i<C;i++) a[i]=(i%7-3)*0.25f;
    for (int i=0;i<N;i++) w[i]=(i%11-5)*0.125f;
    for (int i=0;i<R;i++) dy[i]=(i%5-2)*0.5f;
    cf_lora_add(a,w,z,y,R,C,K);
    cf_lora_project(a,w,z,y,R,C,K,0.5f);
    cf_lora_backward(a,w,z,dy,grad,R,C,K);
    cf_lora_pullback(a,w,dy,dw,dx,R,C,K,0.5f);
    for (int k=0;k<K;k++) {
        float h=0, g=0;
        for (int i=0;i<C;i++) h+=w[k*C+i]*a[i];
        if (z[k]!=h) return 1;
        for (int j=0;j<R;j++) {
            g+=dy[j]*w[B+j*K+k];
            if (grad[B+j*K+k]!=dy[j]*h) return 1;
        }
        for (int i=0;i<C;i++) if (grad[k*C+i]!=g*a[i]) return 1;
    }
    for (int i=0;i<N;i++) if (dw[i]!=0.5f*grad[i]) return 1;
    for (int j=0;j<R;j++) {
        float sum=0;
        for (int k=0;k<K;k++) sum+=z[k]*w[B+j*K+k];
        if (y[j]!=1.5f*sum) return 1;
    }
    for (int i=0;i<C;i++) {
        float sum=0;
        for (int j=0;j<R;j++) for (int k=0;k<K;k++)
            sum+=0.5f*dy[j]*w[B+j*K+k]*w[k*C+i];
        if (dx[i]!=sum) return 1;
    }
    return 0;
}

// Exact equivalence with ordered per-example accumulation, including
// nonzero initial gradients and slices of unequal sizes.
static int batch8(int n,int lanes) {
    enum { R=43,C=35,K=8,N=32,P=(C+R)*K };
    float x[N*C],w[P],z[N*K],dz[N*K],dy[N*R],expect[P],got[P];
    for (int i=0;i<P;i++) {
        w[i]=(i%13-6)*0.07f;
        got[i]=expect[i]=(i%7-3)*0.11f;
    }
    for (int i=0;i<n*C;i++) x[i]=(i%37-18)*0.13f;
    for (int i=0;i<n*R;i++) dy[i]=(i%17-8)*0.017f;
    for (int i=0;i<n*K;i++) z[i]=(i%19-9)*0.19f;
    for (int t=0;t<n;t++) {
        cf_lora_backward(x+t*C,w,z+t*K,dy+t*R,expect,R,C,K);
        cf_lora_dz8(w+C*K,dy+t*R,dz+t*K,R);
    }
    for (int i=0;i<lanes;i++) {
        int row=R*i/lanes,col=C*i/lanes;
        cf_lora_batch8(x+col,z,dy+row,dz,got+col,got+(C+row)*K,
                       R,C,n,R*(i+1)/lanes-row,C*(i+1)/lanes-col);
    }
    return memcmp(expect,got,sizeof(got))!=0;
}

static int vocabulary(void) {
    // Each small term is below half an FP32 ulp at the leading one.
    // Discarding all of them would incorrectly report zero loss.
    enum { Vocab=151936 };
    static float y[Vocab];
    for (int i=1;i<Vocab;i++) y[i]=-17;
    double loss=cross_entropy(y,Vocab,0),total=0;
    for (int i=0;i<Vocab;i++) total+=y[i];
    double expected=log(1+(Vocab-1)*exp(-17.0));
    if (!(fabs(loss-expected)<1e-6 && fabs(total)<1e-6)) {
        fprintf(stderr,"softmax loss %.9f expected %.9f, gradient sum %.9f\n",loss,expected,total);
        return 1;
    }
    return 0;
}

int main(void) {
    for (int k=8;k<=32;k+=8) if (wide_rows(k)) return 7;
    if (wide_rows(4) || wide_rows(33)) return 7;
    if (batch8(1,1) || batch8(3,8) || batch8(31,3) || batch8(32,16)) return 8;
    if (vocabulary()) return 6;
    if (projection()) return 5;
    float w[Count],grad[Count]={0},m[Count]={0},v[Count]={0},z[Rank],y[Rows];
    for (int i=0;i<Count;i++) w[i]=(i%13-6)*0.07f;
    memcpy(y,base,sizeof(y));
    cf_lora_add(x,w,z,y,Rows,Cols,Rank);
    double loss=cross_entropy(y,Rows,Target);
    if (!(fabs(loss-reference(w))<0.0001)) return 1;
    for (int step=0;step<2;step++)
        cf_lora_backward(x,w,z,y,grad,Rows,Cols,Rank);
    for (int i=0;i<Count;i++) {
        float old=w[i];
        w[i]=old+0.001f;
        double plus=reference(w);
        w[i]=old-0.001f;
        double minus=reference(w);
        w[i]=old;
        if (!(fabs(grad[i]*0.5-(plus-minus)/0.002)<0.0001)) return 2;
    }
    float before[Count];
    memcpy(before,w,sizeof(w));
    cf_adamw(w,m,v,grad,Count,0.5f,0.01f,10,1000,0.1f);
    for (int i=0;i<Count;i++) {
        double g=grad[i]*0.5;
        double expected=before[i]-0.01*(g/(fabs(g)+1e-8)+0.1*before[i]);
        if (!(fabs(w[i]-expected)<1e-6 && fabs(m[i]-0.1*g)<1e-6 &&
              fabs(v[i]-0.001*g*g)<1e-6)) return 3;
    }
    if (!(reference(w)<loss)) return 4;
    puts("LoRA gradients, stable cross-entropy, accumulation and AdamW passed");
    return 0;
}
