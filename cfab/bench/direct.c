void c_direct(float *restrict x, float *restrict w, float *restrict y, long m, long k, long n) {
    for (long row = 0; row < m; ++row)
        for (long col = 0; col < n; ++col) {
            float sum = 0;
            for (long inner = 0; inner < k; ++inner)
                sum += x[row*k + inner] * w[inner*n + col];
            y[row*n + col] = sum;
        }
}

void c_rows(float *restrict x, float *restrict w, float *restrict y, long m, long k, long n) {
    for (long row = 0; row < m; ++row) {
        float *restrict dst = y + row*n;
        for (long col = 0; col < n; ++col) dst[col] = 0;
        for (long inner = 0; inner < k; ++inner) {
            float a = x[row*k + inner];
            float *restrict src = w + inner*n;
            for (long col = 0; col < n; ++col) dst[col] += a * src[col];
        }
    }
}

void c_indexed(float *restrict x, float *restrict w, float *restrict y, long m, long k, long n) {
    for (long row = 0; row < m; ++row) {
        const long dst = row*n;
        for (long col = 0; col < n; ++col) y[dst + col] = 0;
        for (long inner = 0; inner < k; ++inner) {
            float a = x[row*k + inner];
            const long src = inner*n;
            for (long col = 0; col < n; ++col) y[dst + col] += a * w[src + col];
        }
    }
}
