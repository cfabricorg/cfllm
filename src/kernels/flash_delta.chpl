use CTypes;
use Math;

// Each SIMD lane holds four columns of a 128-element row. The Metal
// caller combines these partial products with a single SIMD sum.
export proc flash_read(state: c_ptrConst(real(32)), x: c_ptrConst(real(32)),
                       result: c_ptr(real(32)), rows: int(32)) {
    forall row in 0..<rows {
        const base = row * 4;
        result[row] = + reduce [i in 0..<4] state[base+i] * x[base+i];
    }
}

// Update a private lane in place. The final two parameters are the
// value for this row and the dot product with the old state.
export proc flash_delta(state: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                        params: c_ptrConst(real(32)), next: c_ptr(real(32)), count: int(32)) {
    forall i in 0..<count {
        const ks = params[0];
        const decay = params[1];
        const beta = params[2];
        const diff = (params[3] - params[4]*ks*decay)*beta*ks;
        next[i] = state[i]*decay + diff*k[i];
    }
}

export proc flash_swiglu(gate: c_ptrConst(real(32)), up: c_ptrConst(real(32)),
                         result: c_ptr(real(32)), count: int(32)) {
    forall i in 0..<count {
        const g = gate[i];
        result[i] = (g / (1.0:real(32) + exp(-g))) * up[i];
    }
}

// The caller shifts the three history values after this in-place SiLU.
export proc flash_conv(x: c_ptrConst(real(32)), prev: c_ptrConst(real(32)),
                       weights: c_ptrConst(real(32)), result: c_ptr(real(32)), count: int(32)) {
    forall i in 0..<count {
        const a = prev[3*i];
        const b = prev[3*i+1];
        const c = prev[3*i+2];
        const d = x[i];
        const v = a*weights[4*i] + b*weights[4*i+1] + c*weights[4*i+2] + d*weights[4*i+3];
        result[i] = v / (1.0:real(32) + exp(-v));
    }
}

// Each lane owns eight ordered score keys. The caller handles ties
// across lanes by taking the smallest token index.
export proc flash_peak(x: c_ptrConst(int(32)), peak: c_ptr(int(32)), rows: int(32)) {
    forall row in 0..<rows {
        peak[row] = max reduce [i in 0..<8] x[row*8+i];
    }
}
