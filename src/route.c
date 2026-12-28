// Pick a compatible worker once before submission. Never switch mid-stream.
int cf_route(int sequence, int count) {
    return count < 1 ? -1 : sequence % count;
}

// thinking is -1 (absent), 0 or 1. Effort is absent, off, low, high, xhigh.
int cf_effort(int thinking, int level) {
    if (!level) return thinking == 0 ? 1 : 3;
    if (thinking == 0 && level != 1) return -1;
    if (thinking == 1 && level == 1) return -1;
    return level;
}
