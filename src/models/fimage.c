#include "fsession.h"
#include "../kernels/fcuda.h"
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>

// Load image codecs only for --image. Fit one RGB frame to the native
// encoder grid. Each 2x2 group becomes one language model input.
static int prepare(const char *path,const FlashVision *v,float *pixels,float *angles) {
    void *lib=dlopen("libgdk_pixbuf-2.0.so.0",RTLD_NOW);
    if (!lib) { fprintf(stderr,"Image input requires GdkPixbuf 2\n"); return 1; }
    void *(*info)(const char *,int *,int *)=dlsym(lib,"gdk_pixbuf_get_file_info");
    void *(*load)(const char *,int,int,int,void *)=dlsym(lib,"gdk_pixbuf_new_from_file_at_scale");
    int (*width)(void *)=dlsym(lib,"gdk_pixbuf_get_width");
    int (*height)(void *)=dlsym(lib,"gdk_pixbuf_get_height");
    int (*stride)(void *)=dlsym(lib,"gdk_pixbuf_get_rowstride");
    int (*channels)(void *)=dlsym(lib,"gdk_pixbuf_get_n_channels");
    unsigned char *(*data)(void *)=dlsym(lib,"gdk_pixbuf_get_pixels");
    void (*release)(void *)=dlsym(lib,"g_object_unref");
    int w,h,bad=1;
    void *img=NULL;
    if (!info || !load || !width || !height || !stride || !channels || !data || !release ||
        !info(path,&w,&h) || w<1 || h<1 || (long)w*h>16777216) goto done;
    img=load(path,FV_SIDE,FV_SIDE,0,NULL);
    if (!img || width(img)!=FV_SIDE || height(img)!=FV_SIDE) goto done;
    int n=channels(img),pitch=stride(img);
    const unsigned char *rgb=data(img);
    if ((n!=3 && n!=4) || !rgb || pitch<n*FV_SIDE) goto done;
    for (int i=0;i<FV_PATCHES;i++) {
        int row=i/48*2+(i/2)%2,col=i/4%12*2+i%2;
        for (int c=0;c<3;c++) for (int y=0;y<14;y++) for (int x=0;x<14;x++) {
            int k=(row*14+y)*pitch+(col*14+x)*n;
            *pixels++=(rgb[k+c]/255.0f-v->mean[c])/v->std[c];
        }
        for (int j=0;j<64;j++) {
            double a=(j<32 ? row : col)*pow(10000.0,-(j%32)/32.0);
            angles[128*i+j]=cos(a);
            angles[128*i+j+64]=sin(a);
        }
    }
    bad=0;
done:
    if (img) release(img);
    dlclose(lib);
    if (bad) fprintf(stderr,"Expected a readable image up to 16 megapixels in %s\n",path);
    return bad;
}

float *flash_image(FlashEngine *e,const char *path,const char *projector,long budget) {
    FlashVision v;
    if (!e->cuda || e->model.shape->family!=FLASH_V) {
        fprintf(stderr,"Image input requires GLM-4.6V-Flash on CUDA\n");
        return NULL;
    }
    if (flash_vision_open(&v,projector)) return NULL;
    // Cover decoder buffers, pixel preprocessing and the vision workspace
    // even though the encoder is released before creating the decoder.
    if (!budget) budget=32000000000L;
    float *result=NULL;
    if (v.file.size>budget-e->estimate-268435456L) {
        fprintf(stderr,"Flash image and projector exceed budget %ld\n",budget);
    } else {
        e->estimate+=v.file.size+268435456L;
        float *pixels=malloc(FV_PATCHES*588*sizeof(float)),*angles=malloc(FV_PATCHES*128*sizeof(float));
        result=malloc(FV_TOKENS*FV_WIDTH*sizeof(float));
        if (!pixels || !angles || !result || prepare(path,&v,pixels,angles) ||
            fg_vision(&v,pixels,angles,result)) {
            free(result);
            result=NULL;
        }
        free(pixels);
        free(angles);
    }
    flash_close(&v.file);
    return result;
}
