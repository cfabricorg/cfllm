// Final Qwen4 attention normalization and sigmoid gate. The MLX merge
// kernel passes eight private channels per lane and a shared mass.
use CTypes;
use Math;

export proc mlx_gate(sums: c_ptrConst(real(32)), gate: c_ptrConst(real(32)),
                     mass: c_ptrConst(real(32)), y: c_ptr(real(32)), count: int(32)) {
    forall j in 0..<count {
        y[j] = (sums[j]/mass[0]) / (1.0:real(32)+exp(-gate[j]));
    }
}
