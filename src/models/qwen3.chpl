// Qwen3 RMS uses a direct scale, unlike the zero-centered Qwen4 weights.
use CTypes;
use Math;
extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

export proc cf_q3_rms(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                      y: c_ptr(real(32)), n: int(32)) {
    const ss = + reduce [i in 0..<n] x[i] * x[i];
    const scale = 1.0:real(32) / sqrt(ss / n:real(32) + 1e-6:real(32));
    forall i in 0..<n do y[i] = (x[i]*scale) * __builtin_cfabric_bf16(w[i]);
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
        const dot = + reduce [j in 0..<128] q[j]*k[t*1024+j];
        scores[t] = dot * 0.08838834764831845:real(32);
        peak = max(peak, scores[t]);
    }
    var mass: real(32);
    for j in 0..<128 do y[j] = 0.0:real(32);
    for t in 0..<visible {
        const a = exp(scores[t]-peak);
        mass += a;
        for j in 0..<128 do y[j] += a*v[t*1024+j];
    }
    forall j in 0..<128 do y[j] /= mass;
}
