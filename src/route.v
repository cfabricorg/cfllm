module gateway

// Every entry in this pool must implement the same Qwen4 contract.
// Choose once before submission. Never switch workers mid-stream.
@[export: 'cf_route']
pub fn route(sequence int, count int) int {
    if count < 1 { return -1 }
    return sequence % count
}
