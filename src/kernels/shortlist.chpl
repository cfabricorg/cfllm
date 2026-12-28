use CTypes;

// Keep a frequent prefix and every control page. Spend the remaining
// budget on pages seen in the prompt, breaking ties by lower merge rank.
// Emit sorted page IDs so equal logits still favor the lowest token ID.
export proc cf_vocab_pages(hits: c_ptrConst(int(32)), pages: int(32),
                           common: int(32), control: int(32), budget: int(32),
                           selected: c_ptr(int(32))): int(32) {
    if common < 0 || common > control || control > pages ||
       budget > pages || budget < common + (pages-control) then return 0:int(32);
    // Count frequencies in a bounded histogram. A long repetitive prompt
    // cannot crowd out all the pages used just once.
    var counts: [0..8] int(32);
    for i in common..<control {
        const bucket = min(8, hits[i]:int);
        counts[bucket] += 1;
    }
    var left = budget - common - (pages-control);
    var cutoff = 8;
    while cutoff > 0 && left > counts[cutoff] {
        left -= counts[cutoff];
        cutoff -= 1;
    }
    var n = 0;
    for i in 0..<pages {
        var keep = i < common || i >= control;
        if !keep {
            const bucket = min(8, hits[i]:int);
            if bucket > cutoff then keep = true;
            if bucket == cutoff && left > 0 {
                keep = true;
                left -= 1;
            }
        }
        if keep {
            selected[n] = i:int(32);
            n += 1;
        }
    }
    return n:int(32);
}
