// Compiled only by profile-experts. One SIMD group per rank, with
// DOWN_ROWS consecutive FP32 accumulators per lane and no row tail.
kernel void down_candidate(device const uchar *down [[buffer(0)]], device const float *bias [[buffer(1)]],
    device const float *hidden [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device const float *scores [[buffer(4)]], device const float *x [[buffer(5)]],
    device float *out [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    constexpr uint rows=DOWN_ROWS;
    static_assert(2880%rows==0,"Incomplete row tile");
    threadgroup float partial[4][rows];
    uint i=group.x*rows, lane=tid%32, k=tid/32, slot=group.y*4+k;
    uint r=ids[slot]*2880+i;
    float sum[rows]={}, unused[rows];
    accumulate_rows<false,rows>(down+r*1530,hidden+slot*2880,lane,0,sum,unused);
    for (uint j=0;j<rows;j++) {
        float d=simd_sum(sum[j]);
        if (!lane) partial[k][j]=d+bias[r+j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) for (uint j=0;j<rows;j++) {
        uint dst=group.y*2880+i+j;
        float value=x[dst];
        for (uint rank=0;rank<4;rank++) value+=scores[group.y*4+rank]*partial[rank][j];
        out[dst]=value;
    }
}
