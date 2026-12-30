// Each gate SIMD group consumes its paired up projection after reduction.
use CTypes;
use Math;

export proc mlx_swiglu(gate: c_ptrConst(real(32)), up: c_ptrConst(real(32)),
                       y: c_ptr(real(32)), count: int(32)) {
    forall j in 0..<count {
        y[j] = gate[j] * (1.0:real(32)/(1.0:real(32)+exp(-gate[j]))) * up[j];
    }
}
