use CTypes;

// The first row consumes a committed anchor. A mismatch still supplies
// one valid correction. Subsequent rows depend on the wrong prefix.
export proc cf_verified_rows(draft: c_ptrConst(int(32)), target: c_ptrConst(int(32)),
                             rows: int(32), stop: int(32), alternate: int(32)): int(32) {
    for i in 1..<rows {
        const id = target[i-1];
        if id == stop || id == alternate || id != draft[i-1] then return i:int(32);
    }
    return rows;
}
