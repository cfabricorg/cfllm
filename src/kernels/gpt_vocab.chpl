use CTypes;

extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

// Greedy decode has one state and no vocabulary bias or residual.
export proc gpt_vocab(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                      logits: c_ptr(real(32)), rows: int(32), cols: int(32)) {
    forall row in 0..<rows {
        const base = row * cols;
        logits[row] = + reduce [i in 0..<cols]
            (x[i] * __builtin_cfabric_bf16(w[base + i]));
    }
}
