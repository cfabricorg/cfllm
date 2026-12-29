use CTypes;

extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

// The assistant projects the target token embedding and the preceding
// normalized hidden state together. Keep the two sources in place.
export proc g4draft(x: c_ptrConst(real(32)), state: c_ptrConst(real(32)),
                    w: c_ptrConst(uint(16)), out: c_ptr(real(32)),
                    rows: int(32), cols: int(32)) {
    forall row in 0..<rows {
        const embedding = row*2*cols;
        const previous = embedding+cols;
        out[row] = + reduce [i in 0..<cols]
            (x[i] * __builtin_cfabric_bf16(w[embedding+i]) +
             state[i] * __builtin_cfabric_bf16(w[previous+i]));
    }
}
