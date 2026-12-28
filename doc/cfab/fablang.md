# fablang.md — Designing Fab's Syntax

> This early proposal predates the [revised safety rules](README.md#1-minimal-semantic-core) and the [Chapel roadmap](../chapel.md).
>
> Companion to [the original language comparison](cfllm.md). That document argues *what* CFabric should be.
> This one collects everything learned since, and turns it into decisions about
> *how Fab should look and feel*. Nothing here is implemented. Every claim is
> either reasoning from `cfllm.md` or from published hardware behaviour, and the
> hardware sections cite the mechanism rather than a benchmark we ran.

---

## 0. Purpose and how to use this document

The goal is a language that is:

1. **Idiomatic for tensor/model work** — reads like math, not like plumbing.
2. **Able to reach peak performance on every target we touch.**
3. **Extensible to hardware that does not exist yet.**
4. **Safe by construction**, with safety that costs nothing at runtime.
5. **Predictable** — the programmer can reason about what the compiler will do.

Those five pull against each other. Most of this document is about the
specific places they pull, and the specific syntax that resolves each pull.
Read §2 first (the two-mode split), because most later decisions depend on it.
Read §11 last (the rules that must never be broken).

---

## 1. What we learned from the landscape

Recorded as *what to take* and *what to leave*, because the temptation is to
take everything and end up with nothing idiomatic.

### Julia
- **Take:** mathematical readability; whole-tensor expressions
  (`h @ layer.wq`), broadcasting as default, reductions reading like math.
- **Take:** the idea that a model can be expressed as composition of named
  operations with shapes inferred, never spelled out repeatedly.
- **Leave:** multiple dispatch as the core abstraction. It optimizes the wrong
  thing for kernels — it makes *dispatch* flexible, when we need *tiling* and
  *layout* flexible. It also makes the cost model opaque.
- **Leave:** JIT-first execution. Predictability requires Ahead-of-Time as the
  default, JIT as an option.

### ISPC
- **Take:** the SPMD mental model — you write one program for many lanes.
- **Take:** `uniform` vs `varying` as the distinction that must be *typed*,
  not remembered.
- **Take:** `foreach` as a data-parallel loop with a body, so the parallelism
  has explicit scope.
- **Leave:** being a separate language. Those ideas belong in Fab's kernel
  mode; a second language means a second standard library and a second
  debugger.

### Chapel
- **Take:** locality as a language concept (`on loc`), because placement is
  the dominant cost and cannot be a runtime detail.
- **Take:** `forall` and reduction syntax (`+ reduce values`) — the clearest
  parallel forms in any production language.
- **Take:** the separation of task parallelism (`coforall`) from data
  parallelism (`forall`).
- **Leave:** the runtime's implicit communication decisions. We want placement
  to be explicit and checkable, not inferred at launch.

### Intel/AMD/Apple GPU reality (see §4)
- **Take:** that the accumulator's *location* is a first-class hardware fact,
  not an implementation detail.
- **Leave:** any syntax that hides which memory space a value lives in during
  kernel mode.

### Zig
- **Take:** allocators as explicit parameters. No hidden allocation, ever.
- **Take:** comptime as a real, ordinary part of the language rather than a
  preprocessor.
- **Leave:** manual `defer` discipline for everything. We want ownership-based
  lifetimes so the common case needs no annotations.

### Ada
- **Take:** protected objects and structured concurrency, so a task's lifetime
  is lexically visible.
- **Take:** the idea that concurrency safety is checked at compile time.
- **Leave:** verbosity. Ada's safety is real but paid for in line count; Fab
  must reach the same guarantees with fewer keystrokes.

### Mojo
- **Take:** the `fn`/`def` split — a strict form and a convenient form of the
  *same* language. This is the single most useful idea we have taken.
- **Take:** compile-time parameters (`fn foo[N: Int]`) as the mechanism for
  specialization.
- **Take:** MLIR (or an equivalent dialect layering) as the backend strategy:
  define dialects, do not write a code generator from scratch.
- **Leave:** Python syntax for numerics. Parenthesized calls everywhere defeat
  the readability goal of §1 Julia.
- **Leave:** being single-vendor and general-purpose. Fab must be *narrow by
  default*, with general facility available but not required.

### Typed Forth / V
- **Take (Forth):** the idea that compile-time specialization should be
  programmable in the language itself.
- **Take (V):** small language, explicit memory model, no hidden runtime.
- **Leave:** Forth's stack syntax for user-facing code. Keep the power, change
  the surface.

### Triton
- **Take:** that a block-programming model is expressive enough to write
  genuinely fast kernels.
- **Leave:** a single `tile`/`block` abstraction. As §4 shows, "tile" means at
  least three different things on three vendors.
- **Leave:** Python embedding. It forces you into a host language's semantics.

### Summary table

| Source | Adopt | Reject |
|---|---|---|
| Julia | math syntax, tensor composition | dispatch-centric, JIT-first |
| ISPC | SPMD, uniform/varying, `foreach` | separate language |
| Chapel | `on`/locality, `forall`, reductions | implicit communication |
| Zig | explicit allocators, comptime | defer everywhere |
| Ada | protected objects, structured concurrency | verbosity |
| Mojo | fn/def split, compile-time params, MLIR | Python syntax, vendor lock |
| Triton | block programming expressiveness | one universal `tile`, Python host |

---

## 2. The central decision: two modes, one language

Everything else follows from this.

Fab has **two modes** in one language. This is Mojo's `fn`/`def` idea, adopted
because it resolves the readability-vs-control tension that killed every
previous attempt at a single-surface numerical language.

### Model mode (`model`)
- Whole tensors, no threads, no memory spaces, no tiles.
- Hardware terms are **forbidden by the type checker**, not by convention.
- Portable by construction: the same source must compile for every Tier-1
  target (§7).
- This is what users write.

```fab
model Transformer:
    wq: Tensor[f32, [d_model, d_head * n_heads]]
    wk: Tensor[f32, [d_model, d_head * n_kv_heads]]
    wv: Tensor[f32, [d_model, d_head * n_kv_heads]]
    wo: Tensor[f32, [d_head * n_heads, d_model]]
    input_norm: RMSNorm
    post_norm: RMSNorm
    gate: Tensor[f32, [d_model, d_ff]]
    up:   Tensor[f32, [d_model, d_ff]]
    down: Tensor[f32, [d_ff, d_model]]

    forward(x: Tensor[f32, [seq, d_model]]) -> Tensor[f32, [seq, d_model]]:
        h = input_norm(x)
        q = rope(h @ wq)
        k = rope(h @ wk)
        v = h @ wv
        a = attention(q, k, v) @ wo
        g = post_norm(x + a)
        return x + a + (silu(g @ gate) * (g @ up)) @ down
```

That code contains no tile, no lane, no shared memory, and no device. It
cannot be made to depend on those things without failing to typecheck.

### Kernel mode (`kernel`)
- Everything from model mode, plus hardware terms.
- Values carry memory spaces (`reg`, `shared`, `global`, `tmem`, `agpr`, …).
- Execution scope is explicit (`one`, `group`, `wave`, `grid`).
- This is what a small number of people write, and it must be able to beat the
  generic path.

```fab
kernel saxpy[N: Int](a: f32, x: Tensor[f32, [N], global],
                     y: Tensor[f32, [N], global]) exec grid:
    parallel for i in 0 .. N:
        y[i] = a * x[i] + y[i]
```

### Why this and not two languages

- One standard library, one debugger, one type system, one FFI.
- A model can *contain* a kernel call as an explicit optimization, and a
  reviewer can see exactly where portability was traded away.
- The compiler can *reject* a kernel's hardware assumptions when targeting a
  device that lacks them, at compile time.

### The enforcement rule (non-negotiable)

If model mode ever accepts a hardware term "just this once," the split erodes
and within a year there is one mode again. The typechecker must reject
`shared`, `tile`, `exec`, `tmem`, `agpr`, `lane` in a `model`. There must be a
conformance test that a model body containing any of those fails to compile.

---

## 3. What "models" and "kernels" actually are

The two modes express two genuinely different things, and confusing them is a
recurring source of design error.

**A model is a composition.** It declares *what math happens*, over whole
tensors, and nothing about how many threads exist. Its contract: same source,
same results, on every target.

**A kernel is a mapping to hardware.** It declares *which threads exist, what
each one holds, where values live, and how latency is hidden*. Its contract:
same source, *possibly different schedules*, results equal within declared
tolerance.

Consequences to design around:

- Kernels are per-backend artifacts. That is why `cfllm.md`'s tree has
  `kernels/arm64`, `kernels/x64`, `kernels/cuda`, `kernels/hip`,
  `kernels/metal`. That is healthy, not duplication.
- The boundary is negotiable at compile time. A model should be able to lower
  to the same code a human kernel would write. That is `cfllm.md` §1's premise.
- A *generic* kernel may be written in Fab itself (`kernels/generic/`), so a
  new backend does not require a new language.

**The failure mode to watch:** kernel concepts leaking *up* into models. The
symptom is a model file containing `tile_size`. When that appears, either the
compiler's default tiling is too weak, or a genuinely special kernel is being
expressed in the wrong place. Both are fixable; silently allowing it is not.

---

## 4. What the hardware actually forces us to express

This is the section that constrains the syntax most. The three vendors
disagree at a level below instruction encoding, so no single abstraction fits.

| | NVIDIA Blackwell (`tcgen05` / UMMA) | AMD CDNA3/4 (`v_mfma`) | Apple M1–M4 (`simdgroup_matrix`) | Apple M5 (tensor ops) |
|---|---|---|---|---|
| Issue granularity | Whole tile, **one elected thread** issues | Per-**wave64** instruction | Whole **simdgroup (32 lanes)**, must be uniform | Per-core matrix unit |
| Native atom | 128×N×16, N ≤ 256; up to 256×256 with CTA pairs | 16×16×16, 32×32×8, … | **8×8×8** | via `matmul2d` / MPP |
| Accumulator lives in | **TMEM** — 256 KB/SM, 128 lanes × 512 cols of 32-bit | **AGPRs**, sharing a 512-entry budget with VGPRs | **Per-lane registers** (2 floats/thread per 8×8 fragment) | matrix unit |
| Register pressure consequence | ~none | Dominant: `waves/EU = min(8, floor(512 / round_up(VGPR, 16)))` | Severe: doubling the accumulator grid measured ~10× slower | low |
| Dedicated matrix datapath | Yes (5th-gen tensor core) | Yes | **No** — runs on the FP32 pipes | **Yes** |
| Async model | Fully async: MMA writes TMEM, epilogue reads later with `tcgen05.ld` + `wait` | Manual software pipelining, prefetch rings competing for VGPRs | Staging in threadgroup memory + register fragments | new path, provisional |
| What actually wins | Big tiles, deep pipelines | **Smaller atoms often win** (16×16 over 32×32 on MI300X) | **Data reuse** matters more than the MMA call | unclear |

### The three things this forces into the language

1. **Accumulator location must be a type, not a variable.**
   `acc: f32 in tmem` vs `in agpr` vs `in reg`. One source, three mappings.

2. **Execution scope must be explicit and checkable.**
   `exec one` (Blackwell), `exec group(32)` with uniformity enforced
   (Apple), `exec wave(64)` (CDNA). Apple's "uniform control flow only" is a
   *provable* property — the compiler should prove it, not document it.

3. **Tile is at least two levels.**
   - *Algorithmic tile*: which output block this workgroup owns. Portable.
   - *Instruction tile*: which atom the hardware accepts. Per-target.

### Direct design consequences

- Fab must **not** have a `tensor_core` concept. It must have `mma` with a tile
  shape and an accumulator location, and let backends decide whether that maps
  to a dedicated unit, a set of ALUs, or register fragments. Pre-M5 Apple has
  *no* matrix unit; a "use tensor cores" flag would be meaningless there.
- Fab must **not** have one `tile(...)` keyword. Two different levels, or
  backends will fight the syntax.
- Fab must expose *enough* that a slow result is diagnosable: occupancy,
  staging depth, atom size. Never let the IR hide a resource.
- Default lowering should be: stage into shared memory, reuse across the
  group, then use the **smallest** atom that keeps the pipeline full. Measured
  results (M3 Pro tiled GEMM 1.72× naive vs per-tile 1.11×; MI300X preferring
  16×16) point the same way: reuse and register pressure beat atom size.

---

## 5. Syntax principles

These are the rules that decide arguments. Derive specific decisions from them.

**P1. Readability is scoped, not global.**
A construct must be maximally readable *for the person writing that kind of
code*. Model code reads like math. Kernel code reads like a machine. Trying to
make both readable to the same reader produces something readable to neither.

**P2. Every hardware concept must be expressible, though rarely used.**
If the language cannot say it, the programmer cannot reason about being slow.
This is why `acc in tmem` exists despite almost nobody writing it.

**P3. Defaults must be the fast-and-portable path.**
The unmarked program should be portable and decent. Optimization is opting
*in*, visibly, so reviewers can find it.

**P4. Prefer constructs with a body over operators with a glyph.**
`parallel for i in ...:` carries scope and independence. `a |*| b` carries
neither. See §9.

**P5. Syntax must not encode anything a backend has to guess.**
If two targets disagree about what a construct means, split the construct.

**P6. No hidden allocation, no hidden synchronization, no hidden copy.**
Taken from Zig and Ada. Anything that costs is written down, or is a
documented property of a named construct.

**P7. Sugar must be desugared in the spec, mechanically.**
If you cannot state the expansion, the sugar is a new semantic and must be
documented as such.

**P8. Reject early, with a good message.**
`cfllm.md` §9 asks for predictable compilation. A confusing error is a
correctness bug because it pushes people to write unverifiable code.

**P9. The language must be narrow by default.**
Fab is a numerical language first. General facility exists because kernels
need it; it must not be the path of least resistance for application code.

**P10. Every construct must have a defined behavior on every target, or be
rejected on the targets where it is not defined.** No silent emulation that
destroys performance without saying so.

---

## 6. The progressive layer model

Design Fab in layers, each of which is valid standalone. This makes the
language shippable in stages and makes the "narrow by default" rule real.

- **L0 — Numeric.** Scalars, tensors, shapes, arithmetic, reductions, slicing.
  No concurrency at all. Small enough to specify completely. A program at L0
  is trivially portable and is a good CPU baseline.
- **L1 — Composed.** Models: named types, composition, `forward`, automatic
  differentiation, memory-lifetime inference. Still no hardware terms.
- **L2 — Parallel.** `parallel for`, reductions with explicit combinators,
  explicit independence. This is where ISPC's and Chapel's ideas land.
- **L3 — Placed.** `on device`, pipelines, distributed execution. Chapel's
  locality, but checked.
- **L4 — Kernel.** Memory spaces, execution scope, tile shapes, atoms,
  staging, explicit barriers. Everything in §4 lands here.
- **L5 — Escape.** Inline assembly, raw pointers, FFI to C99/Zig/V.
  Deliberately ugly, deliberately rare, always greppable.

**Rule:** the default file is L1. Moving to L2+ must be a visible, greppable
change (a `kernel` declaration, a `pipeline` block, an `unsafe` block). If a
diff introduces L3 syntax into a model file, review catches it by shape.

**Why layers and not features:** a language that lets you write L4 on day one
in a model file has no layers, only hopes.

---

## 7. The IR contract — what Fab must guarantee to the compiler

Fab's syntax is a contract with a backend. Getting the contract right matters
more than the surface, because the surface can change.

### IR levels

```text
  Fab source (model mode) ─┐
                           │  L0/L1
  Fab source (kernel mode) ─┴─┐
                              │   L2/L3/L4
  Parallel tensor IR  ◄───────┘   (portable: what math, on whole tensors)
        │
  Fusion & specialization          (portable: what may be fused/quantized)
        │
  Tile policy IR                   (portable: block tiles, reuse, K-staging)
        │
  ┌─────┴───────────────────────────────────────────┐
  │  Target kernel IR                               │  ← target-shaped,
  │  · MMA atom shape                               │    one dialect,
  │  · accumulator memory space                     │    not one per vendor
  │  · execution scope (one / group / wave / cta_pair)│
  │  · staging depth, async pipeline                │
  └─────┬───────────────────────────────────────────┘
        │
  CFabric low-level IR             (register allocation, scheduling, isel)
        │
  ARM64   x64   NVIDIA   AMD   Apple   TPU   …
```

The single most important claim here: **one parameterized target kernel IR,
not one per vendor.** The moment you fork into `cuda-ir`/`hip-ir`/`metal-ir`,
the `kernels/` directories are genuinely separate languages and
`cfllm.md` §1's premise is dead.

### Targets are described declaratively, not coded per vendor

Adding a target should mean adding a **description**, not a compiler pass.
Sketch:

```toml
[target.nvidia.blackwell]
exec_scopes = ["one", "cta_pair"]
compute = [
  { atom = [128, 256, 16], dtype = "f16", acc = "tmem", async = true },
  { atom = [256, 256, 16], dtype = "f16", acc = "tmem", async = true, scope = "cta_pair" },
]
memory = [
  { name = "tmem", size = "256KiB", layout = "128x512x32b", access = "async" },
  { name = "smem", scope = "cta_pair", size = "228KiB" },
]
constraints = ["cta_group fixed per kernel", "accumulator must be in tmem"]
cost_model = "tmem_budget.toml"
```

```toml
[target.nvidia.hopper]
exec_scopes = ["wavegroup"]
compute = [{ atom = [64, 256, 16], dtype = "f16", acc = "reg", async = true }]
constraints = ["accumulator in registers"]
```

The same shape describes Apple pre-M5 (`atom = [8,8,8]`, `acc = "reg"`,
`async = false`, plus `constraints = ["group-uniform control flow"]`) and
MI300X (`acc = "agpr"`, plus an occupancy formula in `cost_model`). **One
description format, no new IR level per vendor.** If a new hardware idea
requires changing the *tensor* IR's schema, the tensor IR is wrong.

### Requirements on this mechanism

- **Versioned descriptions.** New hardware must not invalidate old ones.
- **Capability queries, not target checks.** Lowering asks "give me an atom
  with these constraints"; the description answers. A scattered
  `if target == nvidia` is the failure signal.
- **Cost models are data.** AMD's occupancy formula, Apple's fragment budget,
  Blackwell's TMEM budget are three unrelated tuning realities. They are
  measured, not derived, so they belong in replaceable data.
- **Round-trip test per target.** Every target must run a reference model and
  match a CPU reference. That test is the definition of "supported".

### Where genuinely different compute models go

TPU fits the above: still tensor algebra, just a systolic array and a big
scratchpad. It is a new description row plus a scheduler, not a new IR level.

Quantum does **not** fit, and must not be forced. Circuits have gates,
measurement and shots; there is no accumulator tile and no K-loop. Lowering a
circuit into the tensor IR produces nonsense. The honest structure:

```text
   Fab (tensors)                 Circuit frontend
        │                              │
    Tensor IR                     Circuit IR
        │                              │
   ┌────┴──────────────────────────────┴────┐
   │   Execution plan (what runs where, when)│  ← genuinely shared
   └────┬──────────────────────────────┬────┘
   Target kernel IR                Circuit lowering
        │                              │
   CFabric low-level IR          pulse / QIR / vendor SDK
```

What gets *extended* for future hardware is the **description format and the
shared infrastructure** — ownership, effects, module system, execution plan.
Not the tensor IR. That is the extensibility that survives.

---

## 8. Proposed surface syntax

Illustrative, not normative. Each block exists to settle a decision.

### 8.1 Types and shapes

```fab
Tensor[f32, [seq, d_model]]
Tensor[q4_k, [seq, d_model]]        # quantized dtype as a type, not a modifier
Tensor[f16, [M, N], tmem]           # kernel mode only
```

Shape is part of the type. Quantization is part of the type. Memory space is
part of the type **only in kernel mode**.

Why: `cfllm.md` §5 wants quantization-aware specialization. That is impossible
if quantization is a runtime flag.

### 8.2 Model definitions

```fab
model Attention:
    n_heads: Int = 8
    d_head:  Int = 64

    forward(q: Tensor[f32, [s, h, d]],
            k: Tensor[f32, [s, h, d]],
            v: Tensor[f32, [s, h, d]]) -> Tensor[f32, [s, h, d]]:
        scores = softmax(q @ transpose(k, 1, 2) / sqrt(d))
        return scores @ v
```

Named parameters, explicit shapes, no globals, no mutable module state.
Composition by field, as in `cfllm.md`'s transformer example.

### 8.3 Parallelism — constructs, not operators

```fab
parallel for i in 0 .. n:            # elementwise, independence required
    y[i] = a * x[i] + y[i]

parallel for i, j in 0 ..< M, 0 ..< N:
    c[i, j] = sum(k in 0 ..< K, a[i, k] * b[k, j])

total = values.reduce(+)
maximum = values.reduce(max)
```

Rules:
- `parallel for` requires the compiler to *prove* independence, or the
  program must say `assume_independent` (greppable, reviewable).
- Reductions use `reduce` with an explicit associative combinator, never a
  bare mutation of a shared variable.
- A loop that is not provably independent and not marked is a compile error.
  This is what makes L2 safe rather than hopeful.

### 8.4 Placement

```fab
parallel for device in devices:
    on device: execute(batch)

pipeline model:
    on gpu(0): layers[0 .. 12]
    on gpu(1): layers[12 .. 24]
```

Chapel's idea, but `on` takes a *typed* locator, so the checker can reject
`on tpu` when no TPU is described in the target.

### 8.5 Kernel mode

```fab
kernel gemm[M: Int, N: Int, K: Int](
    a: Tensor[f16, [M, K], shared],
    b: Tensor[f16, [K, N], shared],
    c: Tensor[f32, [M, N], acc],     # backend picks: tmem | agpr | reg
) exec one:                          # or exec group(32) / wave(64)
    stage a, b
    barrier
    c = mma(a, b, c)
```

Key points:
- `acc` without a space means "backend chooses", and the choice is *recorded*
  in the compilation report. Writing `acc in tmem` is allowed and pins it.
- `exec one` / `exec group(32)` / `exec wave(64)` are the three scopes from §4.
  Omitting `exec` means the compiler picks and reports.
- `stage` + `barrier` are explicit because hidden synchronization is forbidden
  by P6.
- This is the level where a vendor escape hatch lives (L5, §6).

### 8.6 What is deliberately *not* in the language

- **No `|*|` operator for parallelism.** See §9.
- **No `tensor_core` / `use_tensor_cores` flag.** Meaningless on pre-M5 Apple.
- **No single `tile` keyword.** Two levels, named separately
  (`block` for algorithmic, `atom` for instruction).
- **No implicit dtype promotion in kernel mode.** Quantization makes it a
  correctness hazard, and explicit casts are cheap to write.
- **No `#pragma`-style comments that change semantics.** If it matters, it is
  syntax; if it is not syntax, it cannot change the program.
- **No global mutable state.** Kernels may not have module-level mutable
  globals; it destroys independence reasoning.

---

## 9. Rejected: the `|*|` parallel operator

Worth recording because it is a tempting shortcut others will propose again.

`xs |*| f` as "parallelize this" fails on five counts:

1. **No scope.** An infix operator between two expressions does not say where
   the loop boundary is. `y[i] = a*x[i] + y[i]` — does `|*|` wrap the whole
   elementwise expression or just one product?
2. **No chaining story.** `a |*| b |*| c` is either two nested parallel ops or
   one three-way op. Reductions read worse: `values |*| sum` is ambiguous with
   any future `|*|` meaning.
3. **Collides visually** with closures (`|x|`) and bitwise or, in a
   C-family-influenced frontend.
4. **Unchecked independence.** It invites parallelizing something with
   aliasing or a mutating closure — exactly the class of bug Ada's protected
   objects exist to prevent.
5. **Hides the lane/device distinction** that §4 says must be visible.

**Where it *would* be acceptable:** as sugar over an already-scoped stage
composition, e.g. `stage1 |*| stage2` in a `pipeline` block, where both sides
are named independent units and the compiler can verify independence. Even
then prefer a word: `parallel(stage1, stage2)`.

---

## 10. The hard problems, and the syntax chosen for each

Each of these is a place where two goals genuinely conflict. The resolution is
the payload of this document.

### 10.1 Readability vs. explicit hardware control
- **Conflict:** `h @ wq` is readable because it hides layout; explicit SIMD is
  fast because it does not.
- **Resolution:** two modes (§2). Model mode hides, kernel mode exposes.
  Never one surface trying to do both.
- **Test:** a model file contains no hardware term; a kernel file may.

### 10.2 Safety vs. aliasing-free performance
- **Conflict:** `cfllm.md` §1 requires equivalent memory and aliasing
  guarantees to reach equivalent machine code; ownership checks cost time if
  they survive to runtime.
- **Resolution:** ownership and effects checked entirely at compile time and
  **erased before codegen**. Zero runtime cost, non-negotiable. If a check
  cannot be erased, the construct is redesigned.
- **Test:** disassembly of a checked and unchecked version of the same kernel
  must be identical.

### 10.3 Predictability vs. autotuning
- **Conflict:** §5 of `cfllm.md` wants layout selection and scheduling;
  §9 wants predictable compilation.
- **Resolution:** fixed defaults; autotuning is opt-in; the chosen schedule is
  **recorded** and reproducible from that record. "Predictable" means "the same
  input gives the same output and the same schedule", not "never tuned".
- **Test:** a build is reproducible byte-for-byte given the recorded schedule.

### 10.4 Portability vs. peak performance
- **Conflict:** generic lowering cannot be best everywhere.
- **Resolution:** three tiers. Tier 1 (NVIDIA, AMD, Apple, x64, ARM64) aims at
  near-peak with hand-tuned descriptions. Tier 2 (TPU-like) gets a description
  plus scheduler. Tier 3 (unseen hardware) gets generic lowering from the
  description. **Claiming Tier 1 everywhere is how projects collapse.**
- **Test:** every Tier-1 target must hit its declared fraction of hand-tuned
  performance, or the target is reclassified.

### 10.5 Expressiveness vs. narrowness
- **Conflict:** general programming power helps kernels; narrowness makes
  models analyzable.
- **Resolution:** the layer model (§6). General facility exists at L4/L5 and
  is *visibly* out of the way at L0/L1.
- **Test:** an L1-only program cannot trigger an L4 feature.

### 10.6 Fusion vs. debuggability
- **Conflict:** aggressive fusion is the main performance win and the main
  reason debuggers show nothing useful.
- **Resolution:** fusion is a named, inspectable pass with explicit boundaries
  (`no_fuse` on a call, and a compiler report listing fused groups). Debug
  builds disable it and say so.
- **Test:** the report names every fused region.

### 10.7 Async vs. understandable order
- **Conflict:** Blackwell's MMA is fully asynchronous; making that invisible
  breaks the mental model; making it manual is painful.
- **Resolution:** `stage`/`barrier`/`wait` are explicit in kernel mode; model
  mode never sees them. Async is a kernel-mode fact, like everything in §4.
- **Test:** a kernel with a missing `wait` is a compile error, not a race.

---

## 11. Rules that must never be broken

Collected, because they are the ones whose violation is unrecoverable.

1. **Model mode contains no hardware term.** Enforced by the typechecker, with
   a conformance test.
2. **All safety is erased before codegen.** No runtime checks for ownership,
   bounds or effects in release builds; checked builds may add them.
3. **One target kernel IR, parameterized by declarative descriptions.** Never
   one IR per vendor.
4. **No hidden allocation, synchronization or copy.** Every cost is written
   down or is a documented property of a named construct.
5. **Every hardware concept in §4 is expressible in kernel mode.** If a
   programmer cannot see why they are slow, the language has failed.
6. **A generic path is never the only path.** For any target, a hand-written
   kernel must be able to beat the generic lowering.
7. **Independence must be proven or declared.** Unproven and undeclared
   parallelism is a compile error.
8. **Sugar is desugared in the spec.** No undocumented semantics.
9. **New hardware extends the description format, not the tensor IR.** If it
   needs a tensor-IR schema change, the design is wrong.
10. **Predictability means reproducibility given a recorded schedule.**

---

## 12. Open questions

Honest list. Do not pretend these are settled.

1. **How much of the target description is language, how much is build
   config?** `acc in tmem` is language. `waves_per_eu = 2` is probably
   config. The line needs drawing, and it will move.
2. **Does kernel mode get its own standard library?** Probably a small one
   (`stage`, `mma`, `barrier`, `atomic`). Its size is the risk: too big and it
   becomes a second language.
3. **How are autotuned schedules recorded, versioned and invalidated?** Data
   format question with correctness implications (10.3).
4. **Can model mode express a *tolerance* contract?** Kernels on different
   backends must agree within tolerance; the language should say what that
   tolerance is rather than leaving it to tests.
5. **How does the execution plan layer (§7) model quantum jobs without
   contaminating tensor types?** Sharing only the plan layer is the current
   answer; whether that is enough is untested.
6. **What is the story for a target with no matrix unit at all** (pre-M5
   Apple, small embedded, DSPs)? Current answer: `mma` maps to ALU sequences;
   the atom becomes a layout hint. Needs measurement, not just assertion.
7. **Does L0 stand alone as a usable language?** If yes, that is a strong
   argument the layering is right. If not, L0 is a fiction.
8. **Where does integer/indices width go?** `cfllm.md` names 64-bit arithmetic
   as the V850 lesson. Defaults for index types in kernels on 32-bit targets
   are an open design point.

---

## 13. Next steps

Ordered, because the wrong order wastes the most time.

1. **Write the IR first, not the grammar.** If the parallel tensor IR and the
   target kernel IR are right, every frontend can target them. `cfllm.md` §9
   already says this; §7 here explains why it is also the extensibility
   answer.
2. **Define the target description schema and populate it for three
   targets**: Blackwell, MI300X, Apple pre-M5. If the same schema cannot
   express all three, the schema is wrong and the syntax will follow it wrong.
3. **Build L0 as a real, complete, small language** and compile it to x64 and
   ARM64. This proves the backend story before any GPU work.
4. **Add L1 + autodiff + one model** (the transformer in `cfllm.md` §5) and
   show the lowered code is sane.
5. **Add L2 with proven independence** and measure against a hand-written
   CPU kernel.
6. **Add L4 for one GPU** (pick the platform with the clearest description,
   probably NVIDIA Hopper/Blackwell), plus the round-trip test.
7. **Only then** the second GPU, because the second is what proves the
   abstraction. The first GPU proves nothing except that you can write a
   backend.

The order matters because step 7 is the only real test of the design. One
backend is a compiler; two backends from one description is a language.
