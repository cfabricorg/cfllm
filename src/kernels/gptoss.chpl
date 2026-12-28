use CTypes;

extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

// One attention state with a bias and optional residual (zeros for Q/K/V).
export proc gpt_linear(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                       bias: c_ptrConst(real(32)), skip: c_ptrConst(real(32)),
                       y: c_ptr(real(32)), rows: int(32), cols: int(32)) {
    forall row in 0..<rows {
        const base = row * cols;
        const s = + reduce [i in 0..<cols] (x[i] * __builtin_cfabric_bf16(w[base + i]));
        y[row] = s + bias[row] + skip[row];
    }
}
