// The C executor gives each lane a disjoint band of weight rows.
// Row-major FP32 buffers. W starts at the first owned row, Y retains
// the full row stride. All reductions have an odd-width fallback.
use CTypes;
use Math;

export proc cf_diff_project(w: c_ptrConst(real(32)), x: c_ptrConst(real(32)),
                            y: c_ptr(real(32)), rows: int(32), cols: int(32),
                            stride: int(32), n: int(32)) {
    for j in 0..<rows {
        const base = j*cols;
        var t = 0;
        while t+4 <= n {
            const start = t*cols;
            var a: real(32);
            var b: real(32);
            var c: real(32);
            var d: real(32);
            for i in 0..<cols {
                const v = w[base+i];
                a += v*x[start+i];
                b += v*x[start+cols+i];
                c += v*x[start+2*cols+i];
                d += v*x[start+3*cols+i];
            }
            y[t*stride+j] = a;
            y[(t+1)*stride+j] = b;
            y[(t+2)*stride+j] = c;
            y[(t+3)*stride+j] = d;
            t += 4;
        }
        for r in t..<n {
            const start = r*cols;
            y[r*stride+j] = + reduce [i in 0..<cols] x[start+i]*w[base+i];
        }
    }
}

// Lanes own columns of both dW and dX. Accumulate through residual
// branches and across all examples before the caller applies AdamW.
export proc cf_diff_grad(w: c_ptrConst(real(32)), x: c_ptrConst(real(32)),
                         dy: c_ptrConst(real(32)), dw: c_ptr(real(32)),
                         dx: c_ptr(real(32)), rows: int(32), cols: int(32),
                         width: int(32), n: int(32)) {
    for j in 0..<rows {
        const base = j*cols;
        for t in 0..<n {
            const g = dy[t*rows+j];
            const start = t*cols;
            foreach i in 0..<width do dw[base+i] += g*x[start+i];
            foreach i in 0..<width do dx[start+i] += g*w[base+i];
        }
    }
}

export proc cf_diff_norm(x: c_ptrConst(real(32)), y: c_ptr(real(32)),
                         n: int(32), width: int(32)) {
    forall t in 0..<n {
        const base = t*width;
        const ss = + reduce [i in 0..<width] x[base+i]*x[base+i];
        const f = 1.0:real(32)/sqrt(ss/width:real(32)+1e-6:real(32));
        foreach i in 0..<width do y[base+i] = x[base+i]*f;
    }
}
