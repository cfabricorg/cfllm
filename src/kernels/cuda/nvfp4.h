static inline float nv_pair(const float *x,float lo,float hi) {
    // Each activation row is aligned and has a multiple of 16 columns.
    // Round the odd product first to retain the scalar FMA ordering.
    unsigned long long pair=cf_cuda_load_f32x2(x);
    return hi*cf_cuda_uint_as_float(pair>>32)+lo*cf_cuda_uint_as_float(pair);
}

static inline float nv_scale(unsigned s) {
#ifdef NV_NATIVE
    return cf_cuda_from_e4m3(s<127 ? s : 127);
#else
    unsigned e=s>>3;
    if (s>=127) return cf_cuda_uint_as_float(0x7fc00000u);
    return e ? cf_cuda_uint_as_float(((e+120)<<23)|((s&7)<<20)) : s*(1.0f/512);
#endif
}
