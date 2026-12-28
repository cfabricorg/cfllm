// FP32 row primitives for Qwen4 HC. The runtime validates spans and strides.
use CTypes;
use Math;

export proc cf_gemma_group(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                           y: c_ptr(real(32)), n: int(32), eps: real(32)) {
    const squares = + reduce [i in 0..<n] x[i] * x[i];
    const scale = 1.0:real(32) / sqrt(squares / n:real(32) + eps);
    forall i in 0..<n {
        const z = x[i] * scale;
        y[i] = z + z * w[i];
    }
}

export proc cf_hc_silu_row(x: c_ptrConst(real(32)), y: c_ptr(real(32)),
                           n: int(32), hc: int(32)) {
    forall i in 0..<n {
        const z = x[i] / hc:real(32);
        y[i] = z / (1.0:real(32) + exp(-z));
    }
}

export proc cf_dot(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                   n: int(32)): real(32) {
    return + reduce [i in 0..<n] x[i] * w[i];
}

// Layer input is the mean of four independently gated, normalized streams.
export proc cf_hc_gate_mix(x: c_ptrConst(real(32)), gate: c_ptrConst(real(32)),
                            y: c_ptr(real(32)), width: int(32)) {
    forall j in 0..<width {
        var sum: real(32);
        for stream in 0..<4 {
            const i = stream*width+j;
            sum += x[i] / (1.0:real(32) + exp(-gate[i]));
        }
        y[j] = sum * 0.25:real(32);
    }
}
