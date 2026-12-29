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

// A Gemma tile consumes one verified anchor and up to 31 proposals.
// Stay inside both the output budget and the contiguous KV ring segment.
// Stop before any drafted end marker. The target will still score it.
export proc cf_g4_rows(ids: c_ptrConst(int(32)), proposals: int(32),
                       room: int(32), vocab: int(32)): int(32) {
    var rows = 1;
    const limit = min(room:int,proposals:int+1);
    while rows < limit {
        const id = ids[rows];
        if id <= 1 || id == 50 || id == 106 || id >= vocab then return rows:int(32);
        rows += 1;
    }
    return rows:int(32);
}

// A complete tile earns four more proposals. Stop growing at one
// 16-row Tensor Core tile. A miss at the
// minimum width gives ordinary decoding a turn. A short tile
// at a stop or ring boundary gives no evidence for a wider draft.
export proc cf_g4_window(width: int(32), rows: int(32), used: int(32)): int(32) {
    if rows < 2 || used < 1 || used > rows then return width;
    if used == rows {
        if rows < width then return width;
        return min(16, width:int+4):int(32);
    }
    if used <= 2 {
        if width <= 4 && used == 1 then return 0:int(32);
        return 4:int(32);
    }
    if 2*used < width then return max(4, width:int-4):int(32);
    return width;
}

// One zeroed array per generation. Slot one tracks the time for a single
// prediction. Other slots track excess cost in hundredths of that time
// for each verification width. Count the correction as useful work.
export proc cf_draft_delay(cost: c_ptr(int(32)), rows: int(32),
                           useful: int(32), micros: int(32)): int(32) {
    if rows < 1 || rows > 8 || useful < 1 || useful > rows || micros <= 0 then return 0:int(32);
    const baseline = cost[1]:int;
    const elapsed = micros:int;
    if rows == 1 {
        if baseline <= 0 then cost[1] = micros;
        else {
            // A single scheduling stall must not make every draft look cheap.
            const sample = min(elapsed,2*baseline);
            cost[1] = ((7*baseline+sample+4)/8):int(32);
        }
        return 0:int(32);
    }
    if baseline <= 0 then return 0:int(32);
    const excess = 100*elapsed/baseline - 100*useful:int;
    const score = 3*cost[rows]:int/4 + max(-100,min(100,excess));
    cost[rows] = score:int(32);
    // Reprobe after a bounded number of committed tokens. Losing on a
    // short suffix never disables a profitable wider continuation.
    if score >= 150 then return 48:int(32);
    if score >= 75 then return 16:int(32);
    if score > 0 then return 8:int(32);
    return 0:int(32);
}

// Align one short changing value between matching token runs. Tool
// templates often encode the same literal differently in prose and JSON.
// Return the two starting positions and lengths, leaving re-encoding
// to the active tokenizer. Prefer the shortest replacement.
export proc cf_copy_span(stored: c_ptrConst(int(32)), n: int(32),
                         live: c_ptrConst(int(32)), m: int(32),
                         span: c_ptr(int(32))): int(32) {
    var a = n:int;
    var b = m:int;
    while a > 0 && b > 0 && stored[a-1] == live[b-1] {
        a -= 1;
        b -= 1;
    }
    if a == 0 && b == 0 then return -1:int(32);
    if n-a < 8 || a <= 8 || b <= 8 then return 0:int(32);
    for total in 2..16 {
        for left in max(1,total-8)..min(8,total-1) {
            const right = total-left;
            const x = a-left;
            const y = b-right;
            if x >= 8 && y >= 8 {
                var j = 0;
                while j < 8 && stored[x-j-1] == live[y-j-1] do j += 1;
                if j == 8 {
                    span[0] = x:int(32);
                    span[1] = left:int(32);
                    span[2] = y:int(32);
                    span[3] = right:int(32);
                    return 1:int(32);
                }
            }
        }
    }
    return 0:int(32);
}

// A CUDA batch can join two ordinary prompt tiles. Leave a single
// trailing position on the FP32 path. Never make an earlier tile
// use the next global attention split or cross a KV ring boundary.
export proc cf_g4_batch(pos: int(32), remaining: int(32),
                        tile: int(32), window: int(32)): int(32) {
    const room = window - pos%window;
    const count = min(remaining:int,2*tile:int);
    if count > room then return min(room,tile):int(32);
    if count == tile+1 then return tile;
    return count:int(32);
}

// A changed suffix and a learned continuation can share a final tile.
// Keep the usual aligned prefix across a ring wrap, for one-row FP32
// endings, and when too little space would remain for verification.
export proc cf_g4_prefix(same: int(32), previous: int(32), prompt: int(32),
                         tile: int(32), ring: int(32)): int(32) {
    const aligned = same - same%tile;
    if prompt < 2 || prompt%tile == 1 then return aligned:int(32);
    var keep = min(same:int, prompt:int-2);
    // If a former one-row ending became part of the new prompt, run
    // that position again using the new prompt's multi-row arithmetic.
    if keep == previous && previous%tile == 1 then keep -= 1;
    if prompt-keep > tile-3 || keep/ring != (prompt-1)/ring then return aligned:int(32);
    return keep:int(32);
}
