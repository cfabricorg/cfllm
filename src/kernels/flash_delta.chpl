use CTypes;
use Math;

// Qwen3.5 uses sixteen key/query heads shared by 32 value heads.
// Read a state row against K before the update and Q after it.
export proc flash_read(state: c_ptrConst(real(32)), x: c_ptrConst(real(32)),
                       result: c_ptr(real(32)), rows: int(32)) {
    forall row in 0..<rows {
        const base = row * 128;
        const head = (row / 128) % 16;
        result[row] = + reduce [i in 0..<128] state[base+i] * x[head*128+i];
    }
}

// One writer per coefficient. All predictions have already been computed.
export proc flash_delta(state: c_ptrConst(real(32)), k: c_ptrConst(real(32)),
                        v: c_ptrConst(real(32)), pred: c_ptrConst(real(32)),
                        params: c_ptrConst(real(32)), next: c_ptr(real(32)), count: int(32)) {
    forall i in 0..<count {
        const row = i / 128;
        const head = row / 128;
        const ks = params[head*3];
        const decay = params[head*3+1];
        const beta = params[head*3+2];
        const diff = (v[row] - pred[row]*ks*decay)*beta*ks;
        next[i] = state[i]*decay + diff*k[(head%16)*128+i%128];
    }
}

export proc flash_swiglu(gate: c_ptrConst(real(32)), up: c_ptrConst(real(32)),
                         result: c_ptr(real(32)), count: int(32)) {
    forall i in 0..<count {
        const g = gate[i];
        result[i] = (g / (1.0:real(32) + exp(-g))) * up[i];
    }
}

// The caller shifts the three history values before this in-place SiLU.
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
