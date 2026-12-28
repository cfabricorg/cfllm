// The target has already chosen the greedy token at each proposed position.
// On a mismatch, all later logits depend on the wrong prefix.
use CTypes;

export proc cf_matching_prefix(draft: c_ptrConst(int(32)),
                                target: c_ptrConst(int(32)),
                                count: int(32), eos: int(32)): int(32) {
    for i in 0..<count {
        if draft[i] != target[i] then return i:int(32);
        if target[i] == eos then return (i+1):int(32);
    }
    return count;
}
