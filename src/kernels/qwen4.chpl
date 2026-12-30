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

// Keep the BF16 affine row packed until the vector operation consumes it.
extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

export proc cf_gemma_bf16(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                           y: c_ptr(real(32)), n: int(32), eps: real(32)) {
    const squares = + reduce [i in 0..<n] x[i] * x[i];
    const scale = 1.0:real(32) / sqrt(squares / n:real(32) + eps);
    forall i in 0..<n {
        const z = x[i] * scale;
        y[i] = z + z * __builtin_cfabric_bf16(w[i]);
    }
}

export proc cf_hc_silu_row(x: c_ptrConst(real(32)), y: c_ptr(real(32)),
                           n: int(32), hc: int(32)) {
    forall i in 0..<n {
        const z = x[i] / hc:real(32);
        y[i] = z / (1.0:real(32) + exp(-z));
    }
}

// Both draft and expert projections consume the gate here. Reuse its buffer.
export proc cf_swiglu(gate: c_ptr(real(32)), up: c_ptrConst(real(32)),
                             n: int(32)) {
    forall i in 0..<n {
        const z = gate[i];
        gate[i] = (z / (1.0:real(32) + exp(-z))) * up[i];
    }
}

export proc cf_dot(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                   n: int(32)): real(32) {
    return + reduce [i in 0..<n] x[i] * w[i];
}

export proc cf_energy(x: c_ptrConst(real(32)), n: int(32)): real(32) {
    return + reduce [i in 0..<n] x[i] * x[i];
}

param keyWidth = 128;
param thirdQuery = 2*keyWidth;
param fourthQuery = 3*keyWidth;

// Each compressed key serves four query heads. The common positive
// 1/sqrt(128) factor leaves the ranking unchanged.
export proc cf_qscore(q: c_ptrConst(real(32)), keys: c_ptrConst(real(32)),
                      scores: c_ptr(real(32)), groups: int(32)) {
    forall row in 0..<groups {
        const base = row * keyWidth;
        const a = + reduce [i in 0..<keyWidth] (q[i] * keys[base + i]);
        const b = + reduce [i in 0..<keyWidth] (q[keyWidth + i] * keys[base + i]);
        const c = + reduce [i in 0..<keyWidth] (q[thirdQuery + i] * keys[base + i]);
        const d = + reduce [i in 0..<keyWidth] (q[fourthQuery + i] * keys[base + i]);
        scores[row] = max(a, 0.0:real(32)) + max(b, 0.0:real(32)) +
                      max(c, 0.0:real(32)) + max(d, 0.0:real(32));
    }
}

param valueWidth = 256;
param valueStride = 2*valueWidth;

proc gateValues(gate: c_ptrConst(real(32)), y: c_ptr(real(32)), mass: real(32)) {
    foreach j in 0..<valueWidth {
        const divisor = 1.0 + exp((-gate[j]):real(64));
        y[j] = ((y[j]/mass):real(64) / divisor):real(32);
    }
}

// Each token holds two contiguous 256-element KV heads. Accumulate in
// token order, reusing one softmax weight across the whole selected head.
export proc cf_attention_values(scores: c_ptrConst(real(32)), values: c_ptrConst(real(32)),
                                gate: c_ptrConst(real(32)), y: c_ptr(real(32)),
                                tokens: int(32), peak: real(32)) {
    const first = exp((scores[0] - peak):real(64)):real(32);
    if tokens == 1 && first == 1.0:real(32) {
        for j in 0..<valueWidth {
            const divisor = 1.0 + exp((-gate[j]):real(64));
            y[j] = (values[j]:real(64) / divisor):real(32);
        }
        return;
    }
    var mass = first;
    for j in 0..<valueWidth do y[j] = first*values[j];
    for t in 1..<tokens {
        const weight = exp((scores[t] - peak):real(64)):real(32);
        mass += weight;
        const base = t*valueStride;
        for j in 0..<valueWidth do y[j] += weight*values[base+j];
    }
    gateValues(gate,y,mass);
}

// Same reduction as cf_attention_values, with absolute token positions
// selected by Qwen4's compressed-key indexer.
export proc cf_sparse_values(scores: c_ptrConst(real(32)), values: c_ptrConst(real(32)),
                             gate: c_ptrConst(real(32)), y: c_ptr(real(32)),
                             rows: c_ptrConst(int(32)), count: int(32), peak: real(32)) {
    var mass = 0.0:real(32);
    if count > 0 {
        const base = rows[0]*valueStride;
        mass = exp((scores[0] - peak):real(64)):real(32);
        foreach j in 0..<valueWidth do y[j] = mass*values[base+j];
    } else {
        for j in 0..<valueWidth do y[j] = 0.0:real(32);
    }
    for t in 1..<count {
        const weight = exp((scores[t] - peak):real(64)):real(32);
        mass += weight;
        const base = rows[t]*valueStride;
        for j in 0..<valueWidth do y[j] += weight*values[base+j];
    }
    gateValues(gate,y,mass);
}

// Layer input is the mean of four independently gated, normalized streams.
export proc cf_hc_gate_mix(x: c_ptrConst(real(32)), gate: c_ptrConst(real(32)),
                            y: c_ptr(real(32)), width: int(32)) {
    forall j in 0..<width {
        var sum: real(32);
        for param stream in 0..<4 {
            const i = stream*width+j;
            sum += x[i] / (1.0:real(32) + exp(-gate[i]));
        }
        y[j] = sum * 0.25:real(32);
    }
}

param deltaWidth = 128;
// A value head owns 128 rows of 128 key coefficients. Two value heads
// share each Q/K pair. State is private to this sequence and layer.
export proc cf_delta_head(q: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                          v: c_ptrConst(real(32)), z: c_ptrConst(real(32)),
                          w: c_ptrConst(real(32)), state: c_ptr(real(32)),
                          y: c_ptr(real(32)), decay: real(32), beta: real(32)) {
    const qq = + reduce [i in 0..<deltaWidth] q[i]*q[i];
    const kk = + reduce [i in 0..<deltaWidth] k[i]*k[i];
    const qs = 1.0:real(32)/sqrt((qq+1e-6:real(32))*deltaWidth:real(32));
    const ks = 1.0:real(32)/sqrt(kk+1e-6:real(32));
    forall j in 0..<deltaWidth {
        const base = j*deltaWidth;
        const pred = + reduce [i in 0..<deltaWidth] state[base+i]*k[i];
        const delta = (v[j]-decay*pred*ks)*beta*ks;
        foreach i in 0..<deltaWidth do state[base+i] = decay*state[base+i]+delta*k[i];
        const value = + reduce [i in 0..<deltaWidth] state[base+i]*q[i];
        y[j] = value*qs;
    }
    const ss = + reduce [j in 0..<deltaWidth] y[j]*y[j];
    const scale = 1.0:real(32)/sqrt(ss/deltaWidth:real(32)+1e-6:real(32));
    forall j in 0..<deltaWidth do y[j] = y[j]*scale*w[j]/(1.0:real(32)+exp(-z[j]));
}

// Depthwise causal convolution with three preceding tokens per channel.
export proc cf_delta_conv(x: c_ptr(real(32)), w: c_ptrConst(real(32)),
                          history: c_ptr(real(32))) {
    forall j in 0..<8192 {
        const i = 3*j;
        const u = x[j];
        const h1 = history[i+1];
        const h2 = history[i+2];
        const a = history[i]*w[4*j] + h1*w[4*j+1] + h2*w[4*j+2] + u*w[4*j+3];
        history[i] = h1;
        history[i+1] = h2;
        history[i+2] = u;
        x[j] = a/(1.0:real(32)+exp(-a));
    }
}

export proc cf_hc_add(x: c_ptr(real(32)), block: c_ptrConst(real(32)),
                      injection: c_ptrConst(real(32))) {
    for h in 0..<4 {
        const scale = 2.0:real(32)/(1.0:real(32)+exp(-injection[h]*0.25:real(32)));
        const base = h*2048;
        forall i in 0..<2048 do x[base+i] += scale*block[i];
    }
}

// Coupled block sampler. These weights are ordinary RMSNorm gains,
// whereas the decoder's Gemma-style gains are offsets from one.
export proc cf_sampler_norm(x: c_ptr(real(32)), w: c_ptrConst(uint(16)), n: int(32)) {
    const ss = + reduce [i in 0..<n] x[i]*x[i];
    const scale = 1.0:real(32) / sqrt(ss/n:real(32)+1e-6:real(32));
    forall i in 0..<n do x[i] = x[i]*scale*__builtin_cfabric_bf16(w[i]);
}

export proc cf_sampler_gru(h: c_ptr(real(32)), x: c_ptrConst(real(32)),
                           y: c_ptrConst(real(32)), bx: c_ptrConst(real(32)),
                           by: c_ptrConst(real(32))) {
    forall i in 0..<1024 {
        const r = 1.0:real(32)/(1.0:real(32)+exp(-(x[i]+bx[i]+y[i]+by[i])));
        const j = i+1024;
        const z = 1.0:real(32)/(1.0:real(32)+exp(-(x[j]+bx[j]+y[j]+by[j])));
        const k = i+2048;
        const u = 2.0:real(32)/(1.0:real(32)+exp(-2.0:real(32)*(x[k]+bx[k]+r*(y[k]+by[k]))))-1.0:real(32);
        h[i] = u + z*(h[i]-u);
    }
}
