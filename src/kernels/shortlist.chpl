use CTypes;

// Keep a frequent prefix and every control page. Spend the remaining
// budget on pages seen in the prompt, breaking ties by lower merge rank.
// Emit sorted page IDs so equal logits still favor the lowest token ID.
export proc cf_vocab_pages(hits: c_ptrConst(int(32)), pages: int(32),
                           common: int(32), control: int(32), budget: int(32),
                           selected: c_ptr(int(32))): int(32) {
    if common < 0 || common > control || control > pages ||
       budget > pages || budget < common + (pages-control) then return 0:int(32);
    if budget == pages {
        foreach i in 0..<pages do selected[i] = i:int(32);
        return pages;
    }
    // Negative counts mark additional required pages, e.g. channel names
    // stored outside the control range. Never evict them for a frequent page.
    param maxHits = 8;
    var counts: [0..maxHits] int(32);
    var left = budget - common - (pages-control);
    for i in common..<control {
        if hits[i] < 0 then left -= 1;
        else {
            const bucket = min(maxHits, hits[i]:int);
            counts[bucket] += 1;
        }
    }
    if left < 0 then return 0:int(32);
    var cutoff = maxHits;
    while cutoff > 0 && left > counts[cutoff] {
        left -= counts[cutoff];
        cutoff -= 1;
    }
    // Copy mandatory ranges directly. Only the middle can consume a
    // histogram bucket, and equal counts must retain their input order.
    foreach i in 0..<common do selected[i] = i:int(32);
    var n = common:int;
    for i in common..<control {
        const count = hits[i];
        const bucket = min(maxHits, count:int);
        if count < 0 || bucket > cutoff || (bucket == cutoff && left > 0) {
            if bucket == cutoff then left -= 1;
            selected[n] = i:int(32);
            n += 1;
        }
    }
    foreach i in control..<pages do selected[n+(i-control)] = i:int(32);
    return (n+(pages-control)):int(32);
}
