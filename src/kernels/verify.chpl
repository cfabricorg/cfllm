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

// A Gemma verification batch consumes one anchor and up to 63 proposals.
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

// A file rewrite often resumes verbatim after a short insertion. Look
// only in the current prompt. All occurrences of the four emitted IDs
// must agree on the proposed continuation. Keep the comparison bounded
// on repetitive input and never read beyond the source into the answer.
export proc cf_source_draft(ids: c_ptrConst(int(32)), prompt: int(32), n: int(32),
                            draft: c_ptr(int(32)), room: int(32)): int(32) {
    param anchor = 4;
    if prompt < anchor+3 || n-prompt < anchor || room < 3 then return 0:int(32);
    var refEnd = 0;
    var seen = 0;
    var length = room:int;
    var pos = prompt:int;
    while pos >= anchor {
        if ids[pos-1] == ids[n-1] && ids[pos-2] == ids[n-2] &&
           ids[pos-3] == ids[n-3] && ids[pos-4] == ids[n-4] {
            if seen >= 16 then return 0:int(32);
            length = min(length,prompt:int-pos);
            if seen == 0 then refEnd = pos;
            else {
                var j = 0;
                while j < length && ids[pos+j] == ids[refEnd+j] do j += 1;
                length = j;
            }
            if length < 3 then return 0:int(32);
            seen += 1;
        }
        pos -= 1;
    }
    if seen == 0 then return 0:int(32);
    for i in 0..<length do draft[i] = ids[refEnd+i];
    return length:int(32);
}

// Tokenizers split paths, line numbers and identifiers into several
// pieces. Part 1 continues a word, part 2 starts one after a space.
// Compare entire words so common digits and subwords stay attached.
export proc cf_code_spans(stored: c_ptrConst(int(32)), left: c_ptrConst(int(32)), n: int(32),
                          live: c_ptrConst(int(32)), right: c_ptrConst(int(32)), m: int(32),
                          spans: c_ptr(int(32)), capacity: int(32)): int(32) {
    var a = n:int;
    var b = m:int;
    var same = 0;
    var fields = 0;
    while a > 0 && b > 0 {
        var i = a-1;
        var j = b-1;
        while i > 0 && left[i] == 1 && left[i-1] != 0 do i -= 1;
        while j > 0 && right[j] == 1 && right[j-1] != 0 do j -= 1;
        var k = 0;
        if a-i == b-j {
            while i+k < a && stored[i+k] == live[j+k] do k += 1;
        }
        if k == a-i {
            same += k;
            if fields > 0 && same >= 8 then return fields:int(32);
        } else {
            if fields >= capacity || left[i] == 0 || right[j] == 0 ||
               same < 2 || (fields == 0 && same < 8) ||
               a-i > 32 || b-j > 32 then return 0:int(32);
            spans[4*fields] = i:int(32);
            spans[4*fields+1] = (a-i):int(32);
            spans[4*fields+2] = j:int(32);
            spans[4*fields+3] = (b-j):int(32);
            fields += 1;
            same = 0;
        }
        a = i;
        b = j;
    }
    if fields == 0 && a == 0 && b == 0 then return -1:int(32);
    return 0:int(32);
}

// Work back from an eight-token suffix in the chat template. Prefer
// the shortest pair of changing spans. Two matching tokens separate
// adjacent fields and eight matching tokens anchor the whole edit.
export proc cf_copy_spans(stored: c_ptrConst(int(32)), n: int(32),
                          live: c_ptrConst(int(32)), m: int(32),
                          spans: c_ptr(int(32)), capacity: int(32)): int(32) {
    var a = n:int;
    var b = m:int;
    while a > 0 && b > 0 && stored[a-1] == live[b-1] {
        a -= 1;
        b -= 1;
    }
    if a == 0 && b == 0 then return -1:int(32);
    if n-a < 8 then return 0:int(32);
    for field in 0..<capacity {
        if a <= 8 || b <= 8 then return 0:int(32);
        var x = 0;
        var y = 0;
        var total = 2;
        while x == 0 && total <= 16 {
            var left = max(1,total-8);
            while x == 0 && left <= min(8,total-1) {
                const right = total-left;
                const i = a-left;
                const j = b-right;
                if i >= 8 && j >= 8 && stored[i-1] == live[j-1] &&
                    stored[i-2] == live[j-2] {
                    x = i;
                    y = j;
                }
                left += 1;
            }
            total += 1;
        }
        if x == 0 then return 0:int(32);
        spans[4*field] = x:int(32);
        spans[4*field+1] = (a-x):int(32);
        spans[4*field+2] = y:int(32);
        spans[4*field+3] = (b-y):int(32);
        a = x;
        b = y;
        while a > 0 && b > 0 && stored[a-1] == live[b-1] {
            a -= 1;
            b -= 1;
        }
        if x-a >= 8 then return (field+1):int(32);
    }
    return 0:int(32);
}

// Only adjacent replay examples share live KV. Reuse complete prompt
// tiles so both runs keep their original one-row FP32 tails.
export proc cf_fit_prefix(a: c_ptrConst(int(32)), n: int(32),
                          b: c_ptrConst(int(32)), m: int(32),
                          tile: int(32)): int(32) {
    var count = 0;
    const limit = min(n,m);
    while count < limit && a[count] == b[count] do count += 1;
    return (count - count%tile):int(32);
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
    if prompt-keep > 2*tile-3 || keep/ring != (prompt-1)/ring then return aligned:int(32);
    return keep:int(32);
}
