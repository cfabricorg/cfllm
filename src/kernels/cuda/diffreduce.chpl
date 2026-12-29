use CTypes;
use Math;

// Each matrix owns eight consecutive [tokens, channels] FP32 planes.
// Keep the binary tree identical for every projection and token count.
inline proc splitSum(p: c_ptrConst(real(32)), i: int, n: int): real(32) {
    return ((p[i] + p[i+n]) + (p[i+2*n] + p[i+3*n])) +
           ((p[i+4*n] + p[i+5*n]) + (p[i+6*n] + p[i+7*n]));
}

// Split the flat query buffer in half, giving all four outputs the
// same extent. Each thread owns four disjoint destinations.
export proc diffqkv(p: c_ptrConst(real(32)), lo: c_ptr(real(32)), hi: c_ptr(real(32)),
                    k: c_ptr(real(32)), v: c_ptr(real(32)), n: int(32)) {
    forall i in 0..<n {
        const q0 = splitSum(p, i, 2*n);
        const q1 = splitSum(p, i+n, 2*n);
        const key = splitSum(p, i+16*n, n);
        const value = splitSum(p, i+24*n, n);
        lo[i] = q0;
        hi[i] = q1;
        k[i] = key;
        v[i] = value;
    }
}

export proc diffadd(p: c_ptrConst(real(32)), y: c_ptr(real(32)), n: int(32)) {
    forall i in 0..<n do y[i] = y[i] + splitSum(p, i, n);
}

export proc diffglu(p: c_ptrConst(real(32)), y: c_ptr(real(32)), n: int(32)) {
    forall i in 0..<n {
        const gate = splitSum(p, i, n);
        const up = splitSum(p, i+8*n, n);
        y[i] = (gate / (1.0:real(32) + exp(-gate))) * up;
    }
}
