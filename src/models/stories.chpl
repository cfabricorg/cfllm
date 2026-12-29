// FP32 TinyStories 260K decoder. C validates the checkpoint dimensions and
// owns read-only weights, two KV spans and scratch space for each sequence.
use CTypes;
use Math;

proc dot(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)), param n: int): real(32) {
    return + reduce [i in 0..<n] x[i] * w[i];
}

proc project(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
             y: c_ptr(real(32)), rows: int, param cols: int)
    where cols == 64 || cols == 172 {
    // All output rows borrow the same input. Keep the row dot in this
    // loop so each width specializes without a call per output.
    forall row in 0..<rows {
        const base = row*cols;
        y[row] = + reduce [i in 0..<cols] x[i] * w[base+i];
    }
}

proc rms(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)), y: c_ptr(real(32))) {
    const square = dot(x,x,64);
    const scale = 1.0:real(32) / sqrt(square / 64.0:real(32) + 1e-5:real(32));
    foreach i in 0..<64 {
        const z = x[i] * scale;
        y[i] = z * w[i];
    }
}

proc rotate(x: c_ptr(real(32)), cosines: c_ptrConst(real(32)),
            sines: c_ptrConst(real(32)), heads: int) {
    for h in 0..<heads {
        for param j in 0..<4 {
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

// A pair of adjacent query heads shares one key and value head.
proc attendPair(q: c_ptrConst(real(32)), keys: c_ptrConst(real(32)),
                values: c_ptrConst(real(32)), scores: c_ptr(real(32)),
                outHead: c_ptr(real(32)), length: int) {
    var peakA = -3.4e38:real(32);
    var peakB = -3.4e38:real(32);
    for t in 0..<length {
        const base = t*32;
        var a: real(32);
        var b: real(32);
        for param i in 0..<8 {
            const k = keys[base+i];
            a += q[i] * k;
            b += q[8+i] * k;
        }
        const sa = a * 0.3535533905932738:real(32);
        const sb = b * 0.3535533905932738:real(32);
        scores[t] = sa;
        scores[512+t] = sb;
        peakA = max(peakA,sa);
        peakB = max(peakB,sb);
    }
    for j in 0..<16 do outHead[j] = 0.0:real(32);
    var massA: real(32);
    var massB: real(32);
    for t in 0..<length {
        const a = exp(scores[t] - peakA);
        const b = exp(scores[512+t] - peakB);
        massA += a;
        massB += b;
        const base = t*32;
        foreach j in 0..<8 do outHead[j] += a * values[base+j];
        foreach j in 0..<8 do outHead[8+j] += b * values[base+j];
    }
    for j in 0..<8 {
        outHead[j] = outHead[j] / massA;
        outHead[j+8] = outHead[j+8] / massB;
    }
}

proc residual(x: c_ptr(real(32)), update: c_ptrConst(real(32))) {
    for j in 0..<64 do x[j] += update[j];
}

// After x, norm, query and context, reuse the two score rows for
// gate and up activations, then the final vocabulary logits.
export proc cf_stories_step(w: c_ptrConst(real(32)), keys: c_ptr(real(32)),
                            values: c_ptr(real(32)), buf: c_ptr(real(32)),
                            token: int, pos: int, sample: int, rows: int): int {
    param attNorm = 512*64;
    param wq = attNorm + 5*64;
    param wk = wq + 5*64*64;
    param wv = wk + 5*32*64;
    param wo = wv + 5*32*64;
    param ffnNorm = wo + 5*64*64;
    param gate = ffnNorm + 5*64;
    param down = gate + 5*172*64;
    param up = down + 5*64*172;
    param finalNorm = up + 5*172*64;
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
        for h in 0..<4 {
            const kv = cache + h*8;
            attendPair(buf + 128+16*h,keys + kv,values + kv,buf + 256,buf + 192+16*h,pos+1);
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
    // The host reads sampling logits at the original offset.
    if sample == 2 {
        project(buf + 64,w,buf + 600,rows,64);
        return 0;
    }
    var best = 0;
    var high = dot(buf + 64,w,64);
    for id in 1..<rows {
        const base = id*64;
        const score = + reduce [i in 0..<64] buf[64+i] * w[base+i];
        if score > high {
            high = score;
            best = id;
        }
    }
    return best;
}
