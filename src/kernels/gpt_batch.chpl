use CTypes;

extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

// Verify several token states against the same vocabulary. Keep logits in
// token order so the same winner reduction works at every batch size.
export proc gpt_batch(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                      y: c_ptr(real(32)), rows: int(32), cols: int(32), batch: int(32)) {
    forall row in 0..<rows {
        foreach t in 0..<batch {
            y[t*rows + row] = + reduce [i in 0..<cols]
                (x[t*cols + i] * __builtin_cfabric_bf16(w[row*cols + i]));
        }
    }
}
