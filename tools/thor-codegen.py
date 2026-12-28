#!/usr/bin/env python3
"""Offline Thor inspection. Run make cfllm first. No toolkit code enters CFLLM."""
import csv
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT = BUILD / "thor-codegen"
SOURCE = ROOT / "src/kernels/cuda"

# Match CFabric's argument ABI and shuffle order. Keep the kernel
# body in the original file. Each generated translation unit has one entry.
HEADER = """
#pragma once
#include <cuda_fp16.h>
#define cf_cuda_from_f16(x) __half2float(__ushort_as_half((unsigned short)(x)))
__device__ __forceinline__ unsigned long long cf_cuda_unpack_e2m1x4(unsigned short codes) {
    unsigned mag=__byte_perm(0xbebcb880,0xc6c4c2c0,codes&0x7777);
    unsigned flip;
    asm("prmt.b32 %0,0x01010101,0x01010101,%1;" : "=r"(flip) : "r"((unsigned)codes));
    mag^=flip<<7;
    return __byte_perm(mag,0,0x1404) | ((unsigned long long)__byte_perm(mag,0,0x3424)<<32);
}
#define cf_cuda_lane() (threadIdx.x & 31u)
#define __cf_tid() ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x)
#define cf_cuda_uint_as_float __uint_as_float
#define cf_cuda_load_f32x2(x) (*(const unsigned long long *)(x))
#define cf_cuda_from_bf16(x) __uint_as_float((unsigned)(x) << 16)
__device__ __forceinline__ float cf_cuda_exp2(float v) {
    float z;
    asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(v));
    return z;
}
__device__ __forceinline__ float cf_cuda_rsqrt(float v) {
    float z;
    asm("rsqrt.approx.f32 %0,%1;" : "=f"(z) : "f"(v));
    return z;
}
__device__ __forceinline__ float cf_cuda_warp_sum(float v) {
    #pragma unroll
    for (int i=16; i; i>>=1) v+=__shfl_xor_sync(0xffffffff,v,i);
    return v;
}
"""
DENSE = ["const unsigned *", "const float *", "float *", "unsigned", "unsigned"]
EXPERT = ["const unsigned short **", "const unsigned char **", "const float *",
          "const float *", "const float *", "float *", "unsigned"]
CASES = {
    "pack": ("pack", "", ["const unsigned *", "unsigned long long *", "unsigned"]),
    "bf16": ("bf16", "", DENSE),
    "mtpbank": ("bf16", "MTP_BANK", DENSE[:3]+["const unsigned *", "unsigned"]),
    "prefill": ("prefill", "", DENSE),
    "prefill2": ("prefill", "PREFILL_ROWS 2", DENSE),
    "prefill3": ("prefill", "PREFILL_ROWS 3", DENSE),
    "prefill5": ("prefill", "PREFILL_ROWS 5", DENSE),
    "prefill6": ("prefill", "PREFILL_ROWS 6", DENSE),
    "prefill7": ("prefill", "PREFILL_ROWS 7", DENSE),
    "prefill8": ("prefill", "PREFILL_ROWS 8", DENSE),
    "split8": ("prefill", "PREFILL_SPLIT", DENSE),
    "experts": ("experts", "", EXPERT),
    "expertdown": ("experts", "EXPERT_DOWN", EXPERT),
    "expertgroup": ("experts", "EXPERT_GROUP", EXPERT[:-1]+["const unsigned *"]),
    "groupdown": ("experts", "EXPERT_GROUP\n#define EXPERT_DOWN", EXPERT[:-1]+["const unsigned *"]),
    "deltaconv": ("deltaconv", "", ["float *", "const unsigned short *", "float *",
                                   "unsigned", "float *"]),
    "delta": ("delta", "", ["const float *", "float *", "const float *", "const float *",
                           "float *", "unsigned", "float *"]),
    "replay": ("replay", "", ["float *", "const float *", "unsigned", "unsigned"]),
}


def compile_reference(name, inline):
    file, define, types = CASES[name]
    function = "mtpbank" if name == "mtpbank" else file
    parameter = "Slots args" if inline else "const unsigned long *args"
    base = "args.values" if inline else "args"
    args = ", ".join(f"({t}){base}[{i}]" for i, t in enumerate(types))
    code = (f"#define {define}\n" if define else "") + f"""
#include "cf_cuda.h"
#define {function} __device__ __forceinline__ {function}
#include "{file}.c"
#undef {function}
struct Slots {{ unsigned long values[{len(types)}]; }};
extern "C" __global__ void cf_k_0({parameter}, unsigned long globals) {{
    {function}({args});
}}
"""
    src = OUT / (name+".cu")
    src.write_text(code)
    ptx = src.with_suffix(".ptx")
    subprocess.run(["nvcc", "-arch=sm_110", "-I", SOURCE, "-I", OUT,
                    "--ptx", src, "-o", ptx], check=True)
    return ptx


def inspect(name, compiler, ptx):
    prefix = OUT / f"{name}-{compiler}"
    cubin = prefix.with_suffix(".cubin")
    log = subprocess.run(["ptxas", "-v", "-arch=sm_110", ptx, "-o", cubin],
                         stderr=subprocess.PIPE, text=True)
    prefix.with_suffix(".stats").write_text(log.stderr)
    if log.returncode:
        raise RuntimeError(log.stderr)
    sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
    prefix.with_suffix(".sass").write_text(sass)
    ops = re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9.]*)", sass)
    if not ops:
        raise ValueError(f"No instructions found for {prefix}")
    reg = re.search(r"Used (\d+) registers", log.stderr)[1]
    spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log.stderr)
    return [name, compiler, reg, *spill.groups(), len(ops)-ops.count("NOP"),
            sum(op.startswith(("LDG.", "LD.")) for op in ops), ops.count("FFMA"), ops.count("SHFL.BFLY"),
            sum(op.startswith("HMMA.") for op in ops)]


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/"cf_cuda.h").write_text(HEADER)
    rows = []
    kernels = re.findall(r'\bptx_(\w+)\[', (BUILD/"device.h").read_text())
    if not kernels:
        raise ValueError("Build the embedded kernels with make cfllm first")
    for name in kernels:
        rows.append(inspect(name, "cfabric", BUILD/(name+".ptx")))
        if name in CASES:
            inline = ".b8 cf_args[" in (BUILD/(name+".ptx")).read_text()
            rows.append(inspect(name, "nvcc", compile_reference(name, inline)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("kernel compiler registers spill_store_bytes spill_load_bytes non_nop global_or_generic_load ffma shuffle hmma".split())
    writer.writerows(rows)


if __name__ == "__main__":
    main()
