use CTypes;

// Copy the exact bits of two FP32 state entries per thread. Both
// allocations are aligned and stay live until the worker stream drains.
export proc qcopy(dst: c_ptr(int), src: c_ptrConst(int), pairs: int(32)) {
    forall i in 0..<pairs do dst[i] = src[i];
}
