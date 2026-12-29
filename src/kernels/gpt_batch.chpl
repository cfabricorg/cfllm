use CTypes;
use GptWeights;

// Project several states through one BF16 matrix. Keep outputs in token
// order for attention, residual addition and vocabulary selection.
export proc gpt_batch(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                      y: c_ptr(real(32)), rows: int(32), cols: int(32), batch: int(32)) {
    forall row in 0..<rows {
        foreach t in 0..<batch {
            y[t*rows + row] = + reduce [i in 0..<cols]
                (x[t*cols + i] * readWeight(w[row*cols + i]));
        }
    }
}
