// Shared differential test for both runtime backends and their simulators.
static int indexed(int cols,int (*send_weight)(const void *,size_t,void **),
                   int (*project)(const float *,int,const CudaOutput *,int,const unsigned char *,unsigned)) {
    enum { rows=6 };
    int count=rows*cols;
    int formats[]={15,3,4};
    const unsigned char indices[]={2,0,1};
    float *x=malloc(3*cols*sizeof(float)),out[3][rows],ref[3][rows];
    CudaOutput ops[3];
    for (int i=0;i<3*cols;i++) x[i]=sinf(i*.0521f);
    for (int j=0;j<3;j++) {
        int fmt=formats[j],bytes=128+count/128*(j ? 68 : 80);
        unsigned char *src=malloc(count),*packed=malloc(bytes);
        float *dense=malloc(count*sizeof(float));
        for (int i=0;i<count;i++) src[i]=(i*43+i/7+31)%256;
        if (j==0) {
            for (int i=0;i<count/16;i++) src[count/2+i]=48+i%17;
            ink_sf4(dense,src,src+count/2,.125f,count);
        } else {
            for (int i=0;i<count/256;i++) {
                unsigned char *b=src+i*(6+32*fmt);
                b[0]=0;
                b[1]=48;
                memset(b+2,255,4);
            }
            ink_unpack(dense,src,fmt,count);
        }
        ink_indexed(packed,src,fmt,count,.125f);
        void *device=NULL;
        if (send_weight(packed,bytes,&device)) return 1;
        ops[j]=(CudaOutput){device,out[j],rows,cols};
        for (int r=0;r<rows;r++) {
            double sum=0;
            for (int k=0;k<cols;k++) sum+=dense[r*cols+k]*x[indices[j]*cols+k];
            ref[j][r]=sum;
        }
        free(dense);
        free(src);
        free(packed);
    }
    if (project(x,3,ops,3,indices,6)) return 1;
    for (int j=0;j<3;j++) for (int i=0;i<rows;i++)
        if (!(fabs(out[j][i]-ref[j][i])<.0002)) {
            fprintf(stderr,"Indexed format %d row %d got %g expected %g\n",formats[j],i,out[j][i],ref[j][i]);
            return 1;
        }
    free(x);
    return 0;
}
