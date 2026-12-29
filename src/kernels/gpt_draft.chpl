use CTypes;

// Predict a continuation from the current request only. Return the number
// of candidate IDs, excluding the already verified anchor at history[n-1].
export proc gpt_draft(history: c_ptrConst(int(32)), n: int(32),
                      draft: c_ptr(int(32)), capacity: int(32)): int(32) {
    if n < 4 || capacity <= 0 then return 0:int(32);
    const size = n:int;
    // Repeated fields can advance independently, e.g. counters in a table.
    // Require three equal differences in every column of a short period.
    for period in 1..min(8,size/4) {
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

    // Keep at most five recent continuations of the longest suffix.
    // Store distances so overlapping copies wrap within known history.
    param maxMatches = 5;
    var offsets: [1..maxMatches] int(32);
    var matches = 0;
    var best = 1;
    const last = history[size-1];
    const bound = min(4096,size-1);
    var distance = 1;
    while distance <= bound && distance + best <= size && best < 32 {
        if history[size-1-distance] == last {
            var length = 1;
            while length < 32 && length+distance < size &&
                  history[size-1-distance-length] == history[size-1-length] {
                length += 1;
            }
            if length > best { best = length; matches = 0; }
            if length == best && length >= 2 && matches < maxMatches {
                matches += 1;
                offsets[matches] = distance:int(32);
            }
        }
        distance += 1;
    }
    if matches == 0 then return 0:int(32);
    // Vote on the first token. On a tie prefer the newest source.
    const ref recent = offsets[1..matches];
    var at = recent[1]:int;
    var support = 0;
    for distance in recent {
        const d = distance:int;
        const candidate = history[size-d];
        var votes = 0;
        for other in recent {
            if candidate == history[size-other:int] then votes += 1;
        }
        if votes > support { support = votes; at = d; }
    }
    // A weak, ambiguous match usually wastes a verification row.
    if best <= 4 && 2*support <= matches then return 0:int(32);
    var guesses = capacity;
    if best < 8 then guesses = 1:int(32);
    // Two independent examples of the same continuation justify a
    // wider check before the suffix itself reaches eight tokens.
    if best >= 3 && best < 8 && matches >= 2 && capacity >= 3 {
        var agree = 0;
        for distance in recent {
            const d = distance:int;
            if d >= 3 && at >= 3 && history[size-d] == history[size-at] &&
               history[size-d+1] == history[size-at+1] &&
               history[size-d+2] == history[size-at+2] then agree += 1;
        }
        if 2*agree > matches then guesses = 3:int(32);
    }
    var source = size-at;
    for j in 0..<guesses {
        draft[j] = history[source];
        source += 1;
        if source == size then source = size-at;
    }
    return guesses;
}

// During cooldown, verify a shorter prefix only if that width has saved
// time. Index by total rows, including the already committed anchor.
export proc draft_width(guesses: int(32), generated: int(32),
                        cost: c_ptrConst(int(32)), retryAt: c_ptrConst(int(32))): int(32) {
    if guesses <= 0 then return 0:int(32);
    if generated >= retryAt[guesses+1] then return guesses;
    var rows = guesses:int;
    while rows >= 2 {
        if generated >= retryAt[rows] && cost[rows] < 0 then return (rows-1):int(32);
        rows -= 1;
    }
    return 0:int(32);
}

// Metal emits one winning row per 128 logits, in vocabulary order.
// Preserve the first winner on ties, including row zero.
export proc gpt_winner(scores: c_ptrConst(real(32)), ids: c_ptrConst(int(32)),
                       rows: int(32)): int(32) {
    var best = 0;
    for i in 0..<rows/128 {
        const candidate = ids[i]:int;
        if candidate < 0 || candidate >= rows then return -1:int(32);
        if scores[candidate] > scores[best] then best = candidate;
    }
    return best:int(32);
}
