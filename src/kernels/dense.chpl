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
        const c = angle[j];
        const s = angle[j+half];
        x[j] = a*c - b*s;
        x[j+half] = b*c + a*s;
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
    // The host may pass INT_MAX as the contiguous capacity. Keep the
    // wrap boundary in 64 bits and compute the remainder just once.
    const limit = capacity:int*stride;
    var start: int;
    if visible > 0 then start = (first % capacity):int*stride;
    var offset = start;
    var peak = -1e30:real(32);
    for t in 0..<visible {
        const off = offset;
        offset += stride;
        if offset == limit then offset = 0;
        const dot = + reduce [j in 0..<width] q[j]*k[off+j];
        scores[t] = dot;
        peak = max(peak, dot);
    }
    var mass: real(32);
    if visible > 0 {
        mass = exp(scores[0]-peak);
        foreach j in 0..<width do y[j] = mass*v[start+j];
    } else {
        for j in 0..<width do y[j] = 0.0:real(32);
    }
    offset = start;
    for t in 1..<visible {
        offset += stride;
        if offset == limit then offset = 0;
        const off = offset;
        const a = exp(scores[t]-peak);
        mass += a;
        foreach j in 0..<width do y[j] += a*v[off+j];
    }
    if mass != 1.0:real(32) {
        forall j in 0..<width do y[j] /= mass;
    }
}

// Fuse adjacent top-k contributions without reordering the sum.
export proc cf_moe_pair(a: c_ptrConst(real(32)), b: c_ptrConst(real(32)),
                        y: c_ptr(real(32)), wa: real(32), wb: real(32),
                        width: int(32), first: int(32)) {
    if first != 0 {
        forall j in 0..<width do y[j] = wa*a[j] + wb*b[j];
    } else {
        forall j in 0..<width do y[j] = (y[j] + wa*a[j]) + wb*b[j];
    }
}

// One Qwen3.5 head. Verification writes into a separate snapshot.
// During decode state and target may point to the same matrix.
export proc cf_flash_delta(q: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                           v: c_ptrConst(real(32)), state: c_ptrConst(real(32)),
                           target: c_ptr(real(32)), y: c_ptr(real(32)),
                           decay: real(32), beta: real(32)) {
    const qq = + reduce [i in 0..<128] q[i]*q[i];
    const kk = + reduce [i in 0..<128] k[i]*k[i];
    const qs = 1.0:real(32)/sqrt(128.0:real(32)*(qq+1e-6:real(32)));
    const ks = 1.0:real(32)/sqrt(kk+1e-6:real(32));
    forall j in 0..<128 {
        const base = j*128;
        const pred = + reduce [i in 0..<128] state[base+i]*k[i];
        const delta = (v[j]-pred*ks*decay)*beta*ks;
        foreach i in 0..<128 do target[base+i] = state[base+i]*decay+delta*k[i];
        const value = + reduce [i in 0..<128] target[base+i]*q[i];
        y[j] = value*qs;
    }
}
