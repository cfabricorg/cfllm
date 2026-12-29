// FP32 row-major A[rank,cols] followed by B[rows,rank]. The host owns all
// spans and supplies disjoint scratch for the rank activations and logits.
use CTypes;
use Math;

// Keep the scale choice out of the row loop. Named row offsets expose
// contiguous dot products for both factors, including odd widths.
proc project(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
             z: c_ptr(real(32)), y: c_ptr(real(32)),
             rows: int(32), cols: int(32), r: int(32), scale: real(32),
             param scaled: bool) {
    forall k in 0..<r {
        const offset = k*cols;
        z[k] = + reduce [i in 0..<cols] x[i] * w[offset+i];
    }
    const base = r*cols;
    forall j in 0..<rows {
        const offset = base+j*r;
        const update = + reduce [k in 0..<r] z[k] * w[offset+k];
        if scaled then y[j] += scale*update;
        else y[j] += update;
    }
}

export proc cf_lora_add(x: c_ptrConst(real(32)), weights: c_ptrConst(real(32)),
                        z: c_ptr(real(32)), logits: c_ptr(real(32)),
                        rows: int(32), cols: int(32), r: int(32)) {
    project(x,weights,z,logits,rows,cols,r,1.0:real(32),false);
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

// For common ranks, stream B and its gradient once in row order.
// Each dz lane still accumulates in increasing row order. The param
// selects either a saved z (dx unused) or recomputation (z unused).
proc backwardBlock(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                   z: c_ptrConst(real(32)), dy: c_ptrConst(real(32)),
                   dw: c_ptr(real(32)), dx: c_ptr(real(32)),
                   rows: int(32), cols: int(32), scale: real(32),
                   param pullback: bool, param rankBlock: int) {
    const D = {0..<rankBlock};
    var scaled: [D] real(32);
    var dz: [D] real(32);
    if pullback {
        for k in D {
            const offset = k*cols;
            const a = + reduce [i in 0..<cols] x[i] * w[offset+i];
            scaled[k] = scale*a;
        }
    }
    for j in 0..<rows {
        const offset = (cols+j)*rankBlock;
        const g = dy[j];
        foreach k in D do dz[k] += g*w[offset+k];
        if pullback {
            foreach k in D do dw[offset+k] += g*scaled[k];
        } else {
            foreach k in D do dw[offset+k] += g*z[k];
        }
    }
    for k in D {
        const offset = k*cols;
        const g = scale*dz[k];
        foreach i in 0..<cols do dw[offset+i] += g*x[i];
        if pullback {
            foreach i in 0..<cols do dx[i] += g*w[offset+i];
        }
    }
}

// Accumulate both factor gradients without constructing a dense update.
export proc cf_lora_backward(x: c_ptrConst(real(32)), weights: c_ptrConst(real(32)),
                             z: c_ptrConst(real(32)), dy: c_ptrConst(real(32)),
                             grad: c_ptr(real(32)), rows: int(32), cols: int(32), r: int(32)) {
    if r == 4 {
        backwardBlock(x,weights,z,dy,grad,grad,rows,cols,1.0:real(32),false,4);
        return;
    }
    for param block in 1..4 {
        param rankBlock = block*8;
        if r == rankBlock {
            backwardBlock(x,weights,z,dy,grad,grad,rows,cols,1.0:real(32),false,rankBlock);
            return;
        }
    }
    const base = r*cols;
    forall k in 0..<r {
        const dz = + reduce [j in 0..<rows] weights[base+j*r+k] * dy[j];
        const offset = k*cols;
        foreach i in 0..<cols do grad[offset+i] += dz * x[i];
    }
    forall j in 0..<rows {
        const offset = base+j*r;
        const g = dy[j];
        foreach k in 0..<r do grad[offset+k] += g * z[k];
    }
}

// Separate the reduction over vocabulary from the update over tokens.
// Each score worker owns one dz. Each gradient worker owns a disjoint
// column slice of A and a disjoint row slice of B for the entire batch.
export proc cf_lora_dz8(b: c_ptrConst(real(32)), dy: c_ptrConst(real(32)),
                        dz: c_ptr(real(32)), rows: int(32)) {
    const D = {0..<8};
    var sums: [D] real(32);
    for j in 0..<rows {
        const offset = j*8;
        const g = dy[j];
        foreach k in D do sums[k] += g*b[offset+k];
    }
    foreach k in D do dz[k] = sums[k];
}

export proc cf_lora_batch8(x: c_ptrConst(real(32)), z: c_ptrConst(real(32)),
                           dy: c_ptrConst(real(32)), dz: c_ptrConst(real(32)),
                           da: c_ptr(real(32)), db: c_ptr(real(32)),
                           rows: int(32), cols: int(32), batch: int(32),
                           height: int(32), width: int(32)) {
    for t in 0..<batch {
        const rankBase = t*8;
        const inputBase = t*cols;
        const outputBase = t*rows;
        for k in 0..<8 {
            const offset = k*cols;
            const g = dz[rankBase+k];
            foreach i in 0..<width do da[offset+i] += g*x[inputBase+i];
        }
        for j in 0..<height {
            const offset = j*8;
            const g = dy[outputBase+j];
            foreach k in 0..<8 do db[offset+k] += g*z[rankBase+k];
        }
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
    project(x,w,z,y,rows,cols,r,scale,true);
}

// One row. Recompute the rank activations and accumulate into all three
// destinations. dx also carries contributions from the frozen projections.
export proc cf_lora_pullback(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                             dy: c_ptrConst(real(32)), dw: c_ptr(real(32)),
                             dx: c_ptr(real(32)), rows: int(32), cols: int(32),
                             r: int(32), scale: real(32)) {
    if r == 4 {
        backwardBlock(x,w,x,dy,dw,dx,rows,cols,scale,true,4);
        return;
    }
    for param block in 1..4 {
        param rankBlock = block*8;
        if r == rankBlock {
            backwardBlock(x,w,x,dy,dw,dx,rows,cols,scale,true,rankBlock);
            return;
        }
    }
    const base = r*cols;
    for k in 0..<r {
        const offset = k*cols;
        const z = + reduce [i in 0..<cols] x[i] * w[offset+i];
        const dz = + reduce [j in 0..<rows] w[base+j*r+k] * dy[j];
        const g = scale*dz;
        foreach i in 0..<cols do dw[offset+i] += g*x[i];
        foreach i in 0..<cols do dx[i] += g*w[offset+i];
        const scaled = scale*z;
        forall j in 0..<rows do dw[base+j*r+k] += scaled*dy[j];
    }
}
