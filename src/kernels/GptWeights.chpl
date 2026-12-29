module GptWeights {
    // CUDA profile replay supplies the storage format explicitly. Reject
    // formats that would reinterpret the model's packed BF16 weights.
    param BF16 = 2;
    config param weightFormat = BF16;

    extern proc __builtin_cfabric_bf16(bits: uint(16)): real(32);

    inline proc readWeight(bits: uint(16), param format: int = weightFormat)
        where format == BF16 do return __builtin_cfabric_bf16(bits);
}
