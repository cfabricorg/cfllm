// FP32 TinyStories 260K decoder. C validates the checkpoint dimensions and
// owns read-only weights, two KV spans and scratch space for each sequence.
use CTypes;
use Math;

proc dot(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)), n: int): real(32) {
    return + reduce [i in 0..<n] x[i] * w[i];
}

proc project(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
             y: c_ptr(real(32)), rows: int, cols: int) {
    for row in 0..<rows do y[row] = dot(x, w + row*cols, cols);
}

proc rms(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)), y: c_ptr(real(32))) {
    const square = dot(x,x,64);
    const scale = 1.0:real(32) / sqrt(square / 64.0:real(32) + 1e-5:real(32));
    forall i in 0..<64 do y[i] = x[i] * scale * w[i];
}

proc rotate(x: c_ptr(real(32)), cosines: c_ptrConst(real(32)),
            sines: c_ptrConst(real(32)), heads: int) {
    for h in 0..<heads {
        for j in 0..<4 {
            const i = h*8 + j*2;
            const c = cosines[j];
            const s = sines[j];
            const a = x[i];
            const b = x[i+1];
            x[i] = a*c - b*s;
            x[i+1] = a*s + b*c;
        }
    }
}

// One query head attends to its own prefix. The two adjacent heads share
// one KV head. Reuse the same 512 score slots across all heads and layers.
proc attend(q: c_ptrConst(real(32)), keys: c_ptrConst(real(32)),
            values: c_ptrConst(real(32)), scores: c_ptr(real(32)),
            outHead: c_ptr(real(32)), length: int) {
    var peak = -3.4e38:real(32);
    for t in 0..<length {
        const score = dot(q, keys + t*32, 8) * 0.3535533905932738:real(32);
        scores[t] = score;
        peak = max(peak,score);
    }
    // Visit each value row once. The eight contiguous channels vectorize
    // independently and each channel still accumulates in prefix order.
    for j in 0..<8 do outHead[j] = 0.0:real(32);
    var mass: real(32);
    for t in 0..<length {
        const z = exp(scores[t] - peak);
        mass += z;
        const base = t*32;
        for j in 0..<8 do outHead[j] += z * values[base+j];
    }
    for j in 0..<8 do outHead[j] = outHead[j] / mass;
}

proc residual(x: c_ptr(real(32)), update: c_ptrConst(real(32))) {
    for j in 0..<64 do x[j] += update[j];
}

// Scratch layout: x, norm, query, context, gate, up, scores.
export proc cf_stories_step(w: c_ptrConst(real(32)), keys: c_ptr(real(32)),
                            values: c_ptr(real(32)), buf: c_ptr(real(32)),
                            token: int, pos: int, sample: int, rows: int): int {
    const attNorm = 512*64;
    const wq = attNorm + 5*64;
    const wk = wq + 5*64*64;
    const wv = wk + 5*32*64;
    const wo = wv + 5*32*64;
    const ffnNorm = wo + 5*64*64;
    const gate = ffnNorm + 5*64;
    const down = gate + 5*172*64;
    const up = down + 5*64*172;
    const finalNorm = up + 5*172*64;
    const cosines = finalNorm + 64 + pos*4;
    const sines = cosines + 512*4;

    for j in 0..<64 do buf[j] = w[token*64+j];
    for layer in 0..<5 {
        const cache = layer * 512 * 32;
        const slot = cache + pos*32;
        rms(buf,w + attNorm+64*layer,buf + 64);
        project(buf + 64,w + wq+4096*layer,buf + 128,64,64);
        project(buf + 64,w + wk+2048*layer,keys + slot,32,64);
        project(buf + 64,w + wv+2048*layer,values + slot,32,64);
        rotate(buf + 128,w + cosines,w + sines,8);
        rotate(keys + slot,w + cosines,w + sines,4);
        for h in 0..<8 {
            const kv = cache + (h/2)*8;
            attend(buf + 128+8*h,keys + kv,values + kv,buf + 600,buf + 192+8*h,pos+1);
        }
        project(buf + 192,w + wo+4096*layer,buf + 64,64,64);
        residual(buf,buf + 64);

        rms(buf,w + ffnNorm+64*layer,buf + 64);
        project(buf + 64,w + gate+11008*layer,buf + 256,172,64);
        project(buf + 64,w + up+11008*layer,buf + 428,172,64);
        for j in 0..<172 {
            const z = buf[256+j];
            buf[256+j] = buf[428+j] * z / (1.0:real(32) + exp(-z));
        }
        project(buf + 256,w + down+11008*layer,buf + 64,64,172);
        residual(buf,buf + 64);
    }
    if sample == 0 then return 0;
    rms(buf,w + finalNorm,buf + 64);
    // After attention the 512 score slots can hold sampling logits.
    if sample == 2 {
        forall id in 0..<rows do buf[600+id] = dot(buf + 64,w + id*64,64);
        return 0;
    }
    var best = 0;
    var high = dot(buf + 64,w,64);
    for id in 1..<rows {
        const score = dot(buf + 64,w + id*64,64);
        if score > high {
            high = score;
            best = id;
        }
    }
    return best;
}
