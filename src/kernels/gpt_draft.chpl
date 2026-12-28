use CTypes;

// Predict a continuation from the current request only. Return the number
// of candidate IDs, excluding the already verified anchor at history[n-1].
export proc gpt_draft(history: c_ptrConst(int(32)), n: int(32),
                      draft: c_ptr(int(32)), capacity: int(32)): int(32) {
    if n < 4 || capacity <= 0 then return 0:int(32);
    const size = n:int;
    // Repeated fields can advance independently, e.g. counters in a table.
    // Require three equal differences in every column of a short period.
    for period in 1..8 {
        if size >= 4*period {
            var valid = 1;
            var j = 0;
            while j < period && valid == 1 {
                const end = size-period+j;
                const delta = history[end]:int - history[end-period]:int;
                if delta < -32 || delta > 32 ||
                   history[end-period]:int - history[end-2*period]:int != delta ||
                   history[end-2*period]:int - history[end-3*period]:int != delta then valid = 0;
                j += 1;
            }
            if valid == 1 {
                var column = 0;
                var step = 1;
                for k in 0..<capacity {
                    const end = size-period+column;
                    const delta = history[end]:int - history[end-period]:int;
                    const token = history[end]+step*delta;
                    if token < 0 || token > 2147483647 then return k:int(32);
                    draft[k] = token:int(32);
                    column += 1;
                    if column == period { column = 0; step += 1; }
                }
                return capacity;
            }
        }
    }

    // Copy the longest matching suffix. Prefer the most recent occurrence
    // on ties and bound the search even for a 128K prompt.
    var best = 3;
    var at = 0;
    const last = history[size-1];
    const bound = min(4096,size-1);
    var distance = 1;
    while distance <= bound && best < 32 {
        if history[size-1-distance] == last {
            var length = 1;
            while length < 32 && length+distance < size &&
                  history[size-1-distance-length] == history[size-1-length] {
                length += 1;
            }
            if length > best { best = length; at = distance; }
        }
        distance += 1;
    }
    if at == 0 then return 0:int(32);
    var source = size-at;
    for j in 0..<capacity {
        draft[j] = history[source];
        source += 1;
        if source == size then source = size-at;
    }
    return capacity;
}

// A mismatch still supplies one correct next token. Only the matching
// draft inputs and the anchor have usable KV state.
export proc gpt_verified(input: c_ptrConst(int(32)), output: c_ptrConst(int(32)),
                         count: int(32)): int(32) {
    for j in 1..<count {
        if input[j] != output[j-1] then return j:int(32);
    }
    return count;
}
