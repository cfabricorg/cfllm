# CFabric compiler roadmap for CFLLM

This is the work CFLLM needs from its sibling compiler. Paths in this
document are relative to the `../cfabric` checkout beside the CFLLM root.
Keep model-specific formats, thresholds and routing policies in CFLLM.

## Build and linking

Start with the [strict build](PLAN.md#what-only-cfabric-means). Pin the
compiler and runtime together. Add a compiler mode that refuses delegation
to external tools. Until then, trace child processes and repeat the build
with an empty tool search path. Include V's C helpers in the audit.

1. Compile V and Chapel objects with `-c`, then use `--link` with a C caller.
   Test both directions of callbacks and check array descriptors against
   the actual host ABI. Track emitted, linked and executed results separately
   for Linux and macOS on ARM64 and x86-64.
2. Add reduced tests for imported library headers and dynamic dependencies.
   A Linux ARM64 probe with `-lcurl` tried to run `cc`. With `--link`, the
   executable lacked the libcurl dependency. Verify a real transfer at run
   time. Typed `dlopen` bindings worked with installed libevent and libcurl.
3. Diagnose missing symbols and unimplemented operations at build time.
   If testing Rust, run with `CFABRIC_RS_STRICT_SHIMS=1` and check behavior.
   A mixed C and Rust link required explicit panic runtime functions. Require
   thread-local handling and defined C boundary behavior before concurrent use.

## V and the service runtime

Use `src/frontend/v/ROADMAP.md` and the [gateway tests](v.md#delivery-and-tests)
to prioritize the service subset.

- Verify queue capacity, timeout, closure, cancellation and joins. Reclaim
  backing storage for arrays transferred through channels and results returned
  by workers once the final owner releases them. Track retained bytes across
  repeated runs.
- Test foreign callbacks, header constants and by-value structures with
  `--v-cc=cfabric`. Reduce the `net.http` and `veb` failures to compiler
  fixtures. The initial V gateway can call the C transport independently.
- Add an optional strict verification mode for the V subset. Diagnose
  unsupported constructs explicitly. Validate resource transfers and
  checked size calculations before moving parsers into the service.

## Shared verification

Build on `docs/rfc/safetyplan.md` and `src/ir/checked.h`. Preserve the source
location, allocation identity, extent, access permissions and active borrows
for participating frontends. Extend checks to foreign calls, suspended work,
error exits and device leases. Cover unsigned sizes and offsets, conversions
and operation-specific floating-point rules. Keep explicit guards where
static analysis cannot establish a [safety requirement](safety.md).

## Chapel and hardware lowering

Start with `docs/chapel.md` and `src/frontend/chapel/PLAN.md`. Preserve
compatibility with the original MicroChapel examples. Use standard language
fixtures for each new feature.

| Order | Compiler change | Evidence |
|---|---|---|
| 1 | Checked array ABI, rank and stride information, slices, records, promotion and recoverable errors | Round-trip a borrowed view through C. Reject invalid storage and compare the rank-one update against an independent reference. |
| 2 | Compile-time parameters, reductions, task intents and joins | Run the same [projection](chapel.md#target-dependent-parallelism) at multiple sizes. Preserve ordering, capture and completion semantics. |
| 3 | Retain access regions through scheduling. Add tiled loops, fusion, guarded vectorization and a persistent executor interface. | Inspect SIMD instructions and tails. Measure worker counts, copies, allocations and latency on single-token decode and long prefill. |
| 4 | Add device placement, resident arguments, multidimensional launch geometry, shared memory, collectives and asynchronous events. | Execute a projection and a reduction on actual hardware. Exercise partial tiles, packed inputs, failure and cancellation. |
| 5 | Qualify device-specific instructions and direct binary loading independently for each vendor. | Report the code emitted, the loader used and whether a vendor compiler ran. Apply the strict build policy separately. |

For NVIDIA, begin
with `include/cf_cuda.h`, `src/gpu/gpu_ptx.inc` and `src/gpu/gpu_runtime.c`.
Use the [Thor traces](PLAN.md#replacing-the-thor-stack) to prioritize
integer warp reductions and missing FP8 and NVFP4 operations. Require
equivalent completion and lifetime behavior from HIP and Metal.

For each optimization, retain a reduced correctness fixture, check emitted
code and compare the workload before and after the change. Track failed
optimizations separately from unsupported syntax.

## Shared vector lowering

CFabric `bb161099` recognizes FP32 and FP64 scaled row updates from C,
Chapel and Fab. The latter two emit C internally. The common loop matcher
in `src/frontend/c/c_synth_par.inc` recognizes the induction variable with
an optional invariant signed 64-bit offset. It checks matching types and
compares the effective row addresses before vectorizing. A short forward
overlap follows the scalar loop. The scalar tail resumes relative to the
same source row. CFabric `8b95baaf` also guards the chunk limit against
signed underflow in SIMD and scalar unrolled loops.

The typed loop builder in `src/ir/vector_axpy.h` handles broadcast, vector
loads, multiply-adds, stores and pointer increments. Backends select the
instructions. A frontend that bypasses C can call the builder once it proves
the same access and arithmetic conditions. The source matcher remains
specific to the common C path. The [measured speedup](cfab/bench/README.md#shared-vector-lowering-on-thor)
requires unit-stride writes and reads. Arbitrary strided reductions still
need a separate scheduling pass.

Keep ordering, ownership, stride, alignment, permitted contraction and
checked arithmetic visible until a schedule is legal. For future operations,
share the dependence analysis and typed lowering. Leave source syntax and
diagnostics in each frontend and instruction selection in the backend.

## Earlier compiler probes

Linux ARM64 probes against `../cfabric` 1.6.0 used disposable sources. These were separate builds. Rerun the cases on the pinned compiler before relying on them.

| Mechanism | Layer and scratch fixture | Size | Observed result |
|---|---|---|---|
| V `spawn`, channels and `.wait()` | Host orchestration, `stress.v` | 30 lines, 32,768 messages | One producer and two workers, capacities 1, 4 and 64. All nine native runs returned count 32,768 and sum 536,887,296. Explicit receives worked. Iterating directly over a channel failed to compile. |
| Typed Forth slices | Resource checks, `borrow.tforth` | Four one-line programs | Accepted a borrow ending before release. Rejected copying an owner, dropping a borrowed owner and copying a mutable view. |
| Ada task body | Host concurrency, `job.adb` | 10 lines | The numeric example ran. The task-body probe failed compilation. That build used the legacy MicroAda translator. Borrow the idea of protected state and guarded operations. Defer an Ada runtime. |
| C `--parallel=4` | Loop extraction, `tests/core/parallel_alias.c` | Four reported loops | Serial and parallel checksums matched, but all four loops were reported serial on this build. Correct output alone does not demonstrate parallel execution. |

V's direct executable command tried to invoke `cc`. Compiling with `cfabric -c -o stress.o stress.v` then `cfabric --link -o stress stress.o` worked with an empty PATH. This proves a standalone Linux ARM64 path. Before adoption, exercise C interop on every host and measure long-running memory use. CFabric's `src/frontend/v/ROADMAP.md` describes retained worker results. Avoid spawning a thread per request. Keep the C queue implementation available until V passes.

CFabric's `src/ir/parallel_dispatch.inc` in the tested build created and joined pthreads per parallel invocation and ran competing work inline when its global lock was busy. Add an executor interface that accepts an existing pool and a bounded thread budget. Compare it with the current dispatcher on tiny decode, large prefill and concurrent requests. Keep Rust on the parser shortlist if its runtime costs improve. A new frontend must demonstrate a clearer implementation or catch a failure that the current options miss.

**Build findings.** A single C translation unit emitted ELF and Mach-O executables for ARM64 and x86-64 without a child linker. Only Linux ARM64 ran here. Keep normal modular sources and generate one build-only C file with includes where multi-file linking fails. The ARM64 Linux internal linker accepted a C source and a precompiled Fab object. The same cross-link test failed for macOS and x64. Direct Fab executable output and some object links invoked `cc` as a linker driver. Prefer the Fab runner for generators. Test `dlopen` with typed bindings for optional libraries. The internal Linux link omitted the requested `libcfabric` dependency in one probe, while explicit runtime loading passed CFabric's CUDA device-buffer, FP16/BF16 matrix and batch tests.
