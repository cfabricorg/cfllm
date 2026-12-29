use CTypes;
use GptWeights;

// One packed vocabulary vector is shared by four token states. The host
// supplies the vocabulary row and the output slice for this SIMD group.
export proc gpt_head(weight: c_ptrConst(uint(16)), x: c_ptrConst(real(32)),
                     logits: c_ptr(real(32)), tokens: int(32), cols: int(32)) {
    foreach token in 0..<tokens {
        const base = token * cols;
        logits[token] = + reduce [i in 0..<cols]
            (readWeight(weight[i]) * x[base + i]);
    }
}
