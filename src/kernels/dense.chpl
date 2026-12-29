// CPU primitives for contiguous FP32 rows. The caller validates lengths,
// assigns independent query heads and owns the scratch and KV storage.
use CTypes;
use Math;

export proc cf_rms_row(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                       y: c_ptr(real(32)), n: int(32), eps: real(32)) {
    const ss = + reduce [i in 0..<n] x[i] * x[i];
    const scale = 1.0:real(32) / sqrt(ss / n:real(32) + eps);
    foreach i in 0..<n {
        const z = x[i] * scale;
        y[i] = z * w[i];
    }
}

export proc cf_rotate_halves(x: c_ptr(real(32)), angle: c_ptrConst(real(32)),
                             half: int(32)) {
    forall j in 0..<half {
        const a = x[j];
        const b = x[j+half];
        x[j] = a*angle[j] - b*angle[j+half];
        x[j+half] = b*angle[j] + a*angle[j+half];
    }
}

export proc cf_geglu(gate: c_ptr(real(32)), up: c_ptrConst(real(32)), n: int(32)) {
    forall i in 0..<n {
        const x = gate[i];
        const z = 0.7978845608:real(32) * x * (1.0:real(32) + 0.044715:real(32)*x*x);
        gate[i] = (x / (1.0:real(32) + exp(-2.0:real(32)*z))) * up[i];
    }
}

// One query, unscaled scores. Wrap the absolute position for a
// circular cache. Pass the context limit for contiguous storage.
export proc cf_attend_row(q: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                          v: c_ptrConst(real(32)), scores: c_ptr(real(32)),
                          y: c_ptr(real(32)), visible: int(32),
                          width: int(32), stride: int(32), first: int(32), capacity: int(32)) {
    var peak = -1e30:real(32);
    for t in 0..<visible {
        const off = ((first+t) % capacity)*stride;
        const dot = + reduce [j in 0..<width] q[j]*k[off+j];
        scores[t] = dot;
        peak = max(peak, dot);
    }
    var mass: real(32);
    for j in 0..<width do y[j] = 0.0:real(32);
    for t in 0..<visible {
        const off = ((first+t) % capacity)*stride;
        const a = exp(scores[t]-peak);
        mass += a;
        for j in 0..<width do y[j] += a*v[off+j];
    }
    forall j in 0..<width do y[j] /= mass;
}
