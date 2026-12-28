// FP32 row-major A[rank,cols] followed by B[rows,rank]. The host owns all
// spans and supplies disjoint scratch for the rank activations and logits.
use CTypes;
use Math;

export proc cf_lora_add(x: c_ptrConst(real(32)), weights: c_ptrConst(real(32)),
                        z: c_ptr(real(32)), logits: c_ptr(real(32)),
                        rows: int(32), cols: int(32), r: int(32)) {
    forall k in 0..<r {
        z[k] = + reduce [i in 0..<cols] weights[k*cols+i] * x[i];
    }
    const base = r*cols;
    forall j in 0..<rows {
        const update = + reduce [k in 0..<r] weights[base+j*r+k] * z[k];
        logits[j] += update;
    }
}

// Replace the logits with d(loss)/d(logits) after saving the target margin.
export proc cf_softmax_grad(logits: c_ptr(real(32)), margin: c_ptr(real(32)), n: int(32), target: int(32)): real(32) {
    var peak = logits[0];
    for i in 1..<n do peak = max(peak, logits[i]);
    margin[0] = peak - logits[target];
    // The individual tail probabilities can sit below one FP32 ulp at
    // the peak. Sum in double before rounding the normalizer once.
    var total: real(64);
    for i in 0..<n {
        const p = exp(logits[i] - peak);
        logits[i] = p;
        total += p:real(64);
    }
    const mass = total:real(32);
    forall i in 0..<n do logits[i] = logits[i] / mass;
    logits[target] -= 1.0:real(32);
    return mass;
}

// Accumulate both factor gradients without constructing a dense update.
export proc cf_lora_backward(x: c_ptrConst(real(32)), weights: c_ptrConst(real(32)),
                             z: c_ptrConst(real(32)), dy: c_ptrConst(real(32)),
                             grad: c_ptr(real(32)), rows: int(32), cols: int(32), r: int(32)) {
    const base = r*cols;
    forall k in 0..<r {
        const dz = + reduce [j in 0..<rows] weights[base+j*r+k] * dy[j];
        for i in 0..<cols do grad[k*cols+i] += dz * x[i];
    }
    forall j in 0..<rows {
        for k in 0..<r do grad[base+j*r+k] += dy[j] * z[k];
    }
}

// The host supplies the clipped gradient scale and inverse bias corrections.
export proc cf_adamw(w: c_ptr(real(32)), m: c_ptr(real(32)), v: c_ptr(real(32)),
                     grad: c_ptrConst(real(32)), n: int(32), scale: real(32),
                     lr: real(32), corr1: real(32), corr2: real(32), decay: real(32)) {
    forall i in 0..<n {
        const g = scale * grad[i];
        m[i] = 0.9:real(32)*m[i] + 0.1:real(32)*g;
        v[i] = 0.999:real(32)*v[i] + 0.001:real(32)*g*g;
        const update = m[i]*corr1 / (sqrt(v[i]*corr2) + 1e-8:real(32));
        w[i] -= lr * (update + decay*w[i]);
    }
}

// A projection adapter contributes scale * B(Ax), with scale = alpha/rank.
// z holds rank scratch elements. The base projection has already written y.
export proc cf_lora_project(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                            z: c_ptr(real(32)), y: c_ptr(real(32)),
                            rows: int(32), cols: int(32), r: int(32), scale: real(32)) {
    forall k in 0..<r {
        z[k] = + reduce [i in 0..<cols] w[k*cols+i] * x[i];
    }
    const base = r*cols;
    forall j in 0..<rows {
        const d = + reduce [k in 0..<r] w[base+j*r+k] * z[k];
        y[j] += scale*d;
    }
}

// One row. Recompute the rank activations and accumulate into all three
// destinations. dx also carries contributions from the frozen projections.
export proc cf_lora_pullback(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                             dy: c_ptrConst(real(32)), dw: c_ptr(real(32)),
                             dx: c_ptr(real(32)), rows: int(32), cols: int(32),
                             r: int(32), scale: real(32)) {
    const base = r*cols;
    for k in 0..<r {
        const z = + reduce [i in 0..<cols] w[k*cols+i] * x[i];
        const dz = + reduce [j in 0..<rows] w[base+j*r+k] * dy[j];
        const g = scale*dz;
        forall i in 0..<cols {
            dw[k*cols+i] += g*x[i];
            dx[i] += g*w[k*cols+i];
        }
        forall j in 0..<rows do dw[base+j*r+k] += (scale*z)*dy[j];
    }
}
