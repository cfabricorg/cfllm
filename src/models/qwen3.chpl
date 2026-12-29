// Qwen3 RMS uses a direct scale, unlike the zero-centered Qwen4 weights.
use CTypes;
use Math;
param headWidth = 128;
param kvStride = 8 * headWidth;
param scoreScale = 0.08838834764831845:real(32);

extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

export proc cf_q3_rms(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                      y: c_ptr(real(32)), n: int(32)) {
    const ss = + reduce [i in 0..<n] x[i] * x[i];
    const scale = 1.0:real(32) / sqrt(ss / n:real(32) + 1e-6:real(32));
    foreach i in 0..<n {
        const z = x[i] * scale;
        y[i] = z * __builtin_cfabric_bf16(w[i]);
    }
}

// One normalized head. Rotate the two halves together in place.
export proc cf_q3_rope(x: c_ptr(real(32)), angle: c_ptrConst(real(32))) {
    forall j in 0..<64 {
        const a = x[j];
        const b = x[j+64];
        x[j] = a*angle[j] - b*angle[j+64];
        x[j+64] = b*angle[j] + a*angle[j+64];
    }
}

// One query over a visible prefix of [time,8,128]. k and v already
// point at its shared KV head. The caller owns a private scores row.
export proc cf_q3_attend(q: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                         v: c_ptrConst(real(32)), scores: c_ptr(real(32)),
                         y: c_ptr(real(32)), visible: int(32)) {
    var peak = -1e30:real(32);
    for t in 0..<visible {
        const base = t*kvStride;
        const dot = + reduce [j in 0..<headWidth] q[j]*k[base+j];
        scores[t] = dot * scoreScale;
        peak = max(peak, scores[t]);
    }
    var mass: real(32);
    for j in 0..<headWidth do y[j] = 0.0:real(32);
    for t in 0..<visible {
        const base = t*kvStride;
        const a = exp(scores[t]-peak);
        mass += a;
        for j in 0..<headWidth do y[j] += a*v[base+j];
    }
    forall j in 0..<headWidth do y[j] /= mass;
}

// Backward operations on FP32 activation rows. Compute the reductions
// before overwriting dy, which may alias dx.
export proc cf_q3_rms_grad(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                           dy: c_ptrConst(real(32)), dx: c_ptr(real(32)), n: int(32)) {
    const ss = + reduce [i in 0..<n] x[i]*x[i];
    const inv = 1.0:real(32) / sqrt(ss/n:real(32) + 1e-6:real(32));
    const dot = + reduce [i in 0..<n] x[i]*dy[i]*__builtin_cfabric_bf16(w[i]);
    const d = (dot/n:real(32))*inv*inv;
    forall i in 0..<n do dx[i] = inv*(dy[i]*__builtin_cfabric_bf16(w[i])-x[i]*d);
}

export proc cf_q3_rope_grad(x: c_ptr(real(32)), angle: c_ptrConst(real(32))) {
    forall j in 0..<64 {
        const a = x[j];
        const b = x[j+64];
        x[j] = a*angle[j] + b*angle[j+64];
        x[j+64] = b*angle[j] - a*angle[j+64];
    }
}

// Replace pre-activation gate and up rows with their respective adjoints.
export proc cf_q3_swiglu_grad(gate: c_ptr(real(32)), up: c_ptr(real(32)),
                              dy: c_ptrConst(real(32)), n: int(32)) {
    forall i in 0..<n {
        const x = gate[i];
        const s = 1.0:real(32)/(1.0:real(32)+exp(-x));
        gate[i] = dy[i]*up[i]*s*(1.0:real(32)+x*(1.0:real(32)-s));
        up[i] = dy[i]*x*s;
    }
}

// Accumulate one scaled, decoded weight row into a disjoint column stripe.
export proc cf_q3_axpy(y: c_ptr(real(32)), x: c_ptrConst(real(32)), a: real(32), n: int(32)) {
    forall i in 0..<n do y[i] += a*x[i];
}

// Keep the destination in a vector across four successive weight rows.
// Preserve the original accumulation order, including a nonzero residual.
export proc cf_q3_axpy4(y: c_ptr(real(32)), x0: c_ptrConst(real(32)),
                        x1: c_ptrConst(real(32)), x2: c_ptrConst(real(32)),
                        x3: c_ptrConst(real(32)), a: c_ptrConst(real(32)), n: int(32)) {
    const a0 = a[0];
    const a1 = a[1];
    const a2 = a[2];
    const a3 = a[3];
    foreach i in 0..<n {
        y[i] = y[i] + a0*x0[i] + a1*x1[i] + a2*x2[i] + a3*x3[i];
    }
}

// Recompute softmax for one query. Each lane owns its entire KV head,
// including all four grouped queries. Only visible prefix slots receive
// gradients. Two private score rows hold probabilities and dP.
export proc cf_q3_attend_grad(q: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                              v: c_ptrConst(real(32)), dy: c_ptrConst(real(32)),
                              dq: c_ptr(real(32)), dk: c_ptr(real(32)), dv: c_ptr(real(32)),
                              p: c_ptr(real(32)), dp: c_ptr(real(32)), visible: int(32)) {
    var peak = -1e30:real(32);
    for t in 0..<visible {
        const base = t*kvStride;
        const dot = + reduce [j in 0..<headWidth] q[j]*k[base+j];
        p[t] = dot * scoreScale;
        peak = max(peak,p[t]);
        dp[t] = + reduce [j in 0..<headWidth] dy[j]*v[base+j];
    }
    var mass: real(32);
    var mean: real(32);
    for t in 0..<visible {
        p[t] = exp(p[t]-peak);
        mass += p[t];
        mean += p[t]*dp[t];
    }
    mean /= mass;
    for j in 0..<headWidth do dq[j] = 0.0:real(32);
    for t in 0..<visible {
        const base = t*kvStride;
        const prob = p[t]/mass;
        const ds = prob*(dp[t]-mean)*scoreScale;
        // The three destinations are disjoint. Expose one contiguous
        // scaled addition per loop, keeping each head in prefix order.
        foreach j in 0..<headWidth do dq[j] += ds*k[base+j];
        foreach j in 0..<headWidth do dk[base+j] += ds*q[j];
        foreach j in 0..<headWidth do dv[base+j] += prob*dy[j];
    }
}
