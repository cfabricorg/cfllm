use CTypes;
use GptWeights;

// CFabric's optional CUDA tuner compares the GPT-OSS width with the
// runtime width. Ordinary builds continue to accept any column count.
@cfabric.tune(0, 2880)
config param fixedCols = 0;

// Greedy decode has one state and no vocabulary bias or residual.
export proc gpt_vocab(x: c_ptrConst(real(32)), w: c_ptrConst(uint(16)),
                      logits: c_ptr(real(32)), rows: int(32), cols: int(32)) {
    forall row in 0..<rows {
        const base = row * cols;
        logits[row] = + reduce [i in 0..<(if fixedCols > 0 then fixedCols else cols)]
            (x[i] * readWeight(w[base + i]));
    }
}
