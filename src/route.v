module gateway

// Every entry in this pool must implement the same Qwen4 contract.
// Choose once before submission. Never switch workers mid-stream.
@[export: 'cf_route']
pub fn route(sequence int, count int) int {
    if count < 1 { return -1 }
    return sequence % count
}

// thinking is -1 (absent), 0 or 1. Effort is absent, off, low, high, xhigh.
@[export: 'cf_effort']
pub fn effort(thinking int, level int) int {
    if level == 0 {
        if thinking == 0 { return 1 }
        return 3
    }
    if thinking == 0 && level != 1 { return -1 }
    if thinking == 1 && level == 1 { return -1 }
    return level
}
