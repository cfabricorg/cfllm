// Qwen4 Exuo decode policies from vllmqwen/kernels/qwen4/tuning/thor_verify.py.
use CTypes;
use Math;

// Eight assignments per token. Save ranks before overwriting any scores.
export proc cf_budget_experts(w: c_ptr(real(32)), ids: c_ptr(int(32)),
                              rows: int(32), percent: real(32)) {
    forall row in 0..<rows {
        const base = row*8;
        var total: real(32);
        var four: real(32);
        var six: real(32);
        // Pack eight ranks as base-eight digits in a register.
        var ranks: int;
        for i in 0..<8 {
            if ids[base+i] < 0 then w[base+i] = 0.0:real(32);
        }
        for i in 0..<8 {
            const score = w[base+i];
            var ahead: int;
            for j in 0..<8 {
                const other = w[base+j];
                if other > score || (other == score && j < i) then ahead += 1;
            }
            ranks = ranks*8 + ahead;
            total += score;
            if ahead < 4 then four += score;
            if ahead < 6 then six += score;
        }
        const threshold = total * percent * 0.01:real(32);
        var keep = 8;
        var mass = total;
        if six >= threshold { keep = 6; mass = six; }
        if four >= threshold { keep = 4; mass = four; }
        var scale = 0.0:real(32);
        if mass > 0 then scale = total / mass;
        for j in 0..<8 {
            const i = 7-j;
            if (ranks % 8) < keep && ids[base+i] >= 0 {
                w[base+i] = w[base+i] * scale;
            } else {
                w[base+i] = 0.0:real(32);
                ids[base+i] = (-1):int(32);
            }
            ranks = ranks / 8;
        }
    }
}

// A wide greedy tile only needs the first four top-16 score rows.
// Once the joint probability falls below the threshold it cannot recover.
export proc cf_dflash_wide(scores: c_ptrConst(real(32)), packed: int(32)): int(32) {
    var threshold = 0.6:real(32);
    if packed != 0 then threshold = 0.3:real(32);
    var survival = 1.0:real(32);
    for step in 0..<4 {
        const base = step*16;
        var peak = scores[base];
        for j in 1..<16 do peak = max(peak,scores[base+j]);
        var mass: real(32);
        for j in 0..<16 do mass += exp(scores[base+j]-peak);
        survival = survival * (1.0:real(32)/mass);
        if !(survival >= threshold) then return 0:int(32);
    }
    return 1:int(32);
}

// Seven draft positions, sixteen candidates each. Scores and proposed tokens
// follow batch order. Cached IDs, temperatures and output follow request slots.
export proc cf_dflash_width(scores: c_ptrConst(real(32)), ids: c_ptrConst(int(32)),
                            tokens: c_ptrConst(int(32)), slots: c_ptrConst(int(32)),
                            temps: c_ptrConst(real(32)), widths: c_ptr(int(32)),
                            rows: int(32), cached: int(32), greedy: real(32),
                            sampled: real(32), cost: real(32)) {
    forall row in 0..<rows {
        const slot = slots[row];
        var temp = temps[slot];
        var threshold = sampled;
        if temp <= 0 { temp = 1.0:real(32); threshold = greedy; }
        var survival = 1.0:real(32);
        var expected = 1.0:real(32);
        var best = 0.01:real(32);
        var width = 1;
        for step in 0..<7 {
            const base = row*112 + step*16;
            var peak = scores[base];
            for j in 1..<16 do peak = max(peak,scores[base+j]);
            var mass: real(32);
            var hit: real(32);
            var found = 0;
            for j in 0..<16 {
                const p = exp((scores[base+j]-peak)/temp);
                mass += p;
                if cached != 0 {
                    if ids[slot*112+step*16+j] == tokens[row*7+step] {
                        hit += p;
                        found = 1;
                    }
                }
            }
            if found == 0 then hit = 1.0:real(32);
            survival = survival * (hit/mass);
            if cost > 0 {
                expected += survival;
                const rate = expected / (100.0:real(32) + (step+1):real(32)*cost);
                if rate > best { best = rate; width = step+2; }
            } else {
                if survival >= threshold then width = step+2;
            }
        }
        widths[slot] = width:int(32);
    }
}
