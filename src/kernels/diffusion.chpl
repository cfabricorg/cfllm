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
        for r in 0..<n {
            const start = r*cols;
            y[r*stride+j] = + reduce [i in 0..<cols] x[start+i]*w[base+i];
        }
    }
}

// Each lane owns complete rows in dW and dX. Keep the two reduction
// orders stable across thread counts, including residual accumulations.
export proc cf_diff_grad(w: c_ptrConst(real(32)), x: c_ptrConst(real(32)),
                         dy: c_ptrConst(real(32)), dw: c_ptr(real(32)),
                         dx: c_ptr(real(32)), rows: int(32), cols: int(32),
                         n: int(32), lane: int(32), lanes: int(32)) {
    for j in rows*lane/lanes..<rows*(lane+1)/lanes {
        const base = j*cols;
        for t in 0..<n {
            const g = dy[t*rows+j];
            const start = t*cols;
            foreach i in 0..<cols do dw[base+i] += g*x[start+i];
        }
    }
    for t in n*lane/lanes..<n*(lane+1)/lanes {
        const start = t*cols;
        for j in 0..<rows {
            const g = dy[t*rows+j];
            const base = j*cols;
            foreach i in 0..<cols do dx[start+i] += g*w[base+i];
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
