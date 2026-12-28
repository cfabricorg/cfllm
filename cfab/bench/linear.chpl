use CTypes;

export proc chapel_direct(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                          y: c_ptr(real(32)), m: int(64), k: int(64), n: int(64)) {
    for row in 0..<m {
        for col in 0..<n {
            const value = + reduce [inner in 0..<k] (x[row*k + inner] * w[inner*n + col]);
            y[row*n + col] = value;
        }
    }
}

export proc chapel_indexed(x: c_ptrConst(real(32)), w: c_ptrConst(real(32)),
                           y: c_ptr(real(32)), m: int(64), k: int(64), n: int(64)) {
    for row in 0..<m {
        const dst = row*n;
        for col in 0..<n do y[dst + col] = 0.0:real(32);
        for inner in 0..<k {
            const a = x[row*k + inner];
            const src = inner*n;
            for col in 0..<n do y[dst + col] += a * w[src + col];
        }
    }
}
