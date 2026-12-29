# Early language comparison

This early proposal compared language features for a shared CFabric
backend. Its premise was that equivalent operations with the same memory
and aliasing guarantees should generate equivalent machine code.
The [current design](../PLAN.md#language-choices) uses C and Chapel.
See the [matched CPU experiments](bench/README.md) for measured results.

## 1. Best language for each responsibility

| Responsibility | Early preference | Alternative | Why |
|---|---|---|---|
| Model architecture | **Fab** | Julia | Readable mathematical expressions |
| Tensor operations | **Julia-style Fab** | Chapel | Natural multidimensional operations |
| CPU SIMD kernels | **ISPC** | Mojo | Explicit data parallelism |
| GPU kernels | **Custom Fab dialect** | Triton-style DSL | Tile-oriented computation |
| Thread scheduling | **Ada** | Chapel | Structured concurrency and synchronization |
| Distributed inference | **Chapel** | Erlang | Parallel computation and locality |
| Remote endpoint routing | **V** | Go | Simple concurrency and networking |
| HTTP and OpenAI API | **V** | Go | Clean application-level code |
| Memory management | **Zig** | C99 | Explicit allocation and memory layouts |
| KV cache management | **Zig** | Ada | Predictable memory and ownership |
| Tokenizers | **Zig** | V | Efficient byte and string processing |
| Model file formats | **Zig** | Typed Forth | Explicit binary layouts |
| Model downloading | **V** | Go | Straightforward networking and filesystem operations |
| Fine-tuning | **Fab** | Julia | Differentiation and mathematical composition |
| Quantization | **ISPC** | Fab | Packed arithmetic and vectorization |
| Sampling algorithms | **Fab** | ISPC | Reductions and probability operations |
| Kernel specialization | **Typed Forth** | Zig | Compile-time composition |
| Configuration | **TOML** | JSON | Declarative and human-editable |
| Hardware interfaces | **C99** | Zig | Minimal ABI boundaries |

The [shortlist](#8-my-preferred-architecture) combined ideas from these languages.

## 2. ISPC deserves serious consideration

ISPC separates lane-local and shared values in a CPU loop.

```c
export void saxpy(
    uniform float a,
    uniform float x[],
    uniform float y[],
    uniform int n
) {
    foreach (i = 0 ... n) {
        y[i] = a * x[i] + y[i];
    }
}
```

- `uniform` values shared across lanes.
- `varying` values independent per lane.
- `foreach` expressing data parallelism.
- Explicit reductions.
- Automatic handling of partially occupied vectors.

A proposed Fab equivalent uses a parallel loop.

```fab
saxpy(a: f32, x: []f32, y: mut []f32):
    parallel for i in 0..x.len:
        y[i] = a * x[i] + y[i]
```

The same operation could target NEON, SVE, AVX2, AVX-512 or GPU execution.

## 3. Chapel might be the most interesting language here

Chapel was designed around large-scale parallel computation. Its ideas are particularly relevant to CFLLM.

```chapel
forall i in 0..<n {
    output[i] = input[i] * scale;
}
```

Reductions are equally readable.

```chapel
var total = + reduce values;
var maximum = max reduce values;
```

And distributed computation has language-level locality.

```chapel
coforall loc in Locales {
    on loc {
        processBatch();
    }
}
```

Imagine adapting those ideas to Fab.

```fab
parallel for device in devices:
    on device:
        execute(batch)
```

Or expressing pipeline parallelism.

```fab
pipeline model:
    on gpu(0): layers[0..12]
    on gpu(1): layers[12..24]
    on gpu(2): layers[24..36]
```

## 4. Ada is worth studying for synchronization

Ada's protected objects are a particularly good idea for preventing concurrency mistakes.

Consider a bounded inference queue.

```ada
protected type Request_Queue is
    entry Push (Item : in Request);
    entry Pop (Item : out Request);
    function Count return Natural;
private
    Size : Natural := 0;
end Request_Queue;
```

The implementation can associate operations with conditions that must hold before execution.

The Fab sketch uses a guarded operation.

```fab
protected Queue[T, capacity]:
    items: Ring[T, capacity]

    push(item: move T) when not items.full:
        items.append(item)

    pop() -> T when not items.empty:
        return items.remove_first()
```

The compiler and runtime would manage synchronization and error handling.

## 5. Julia's expressiveness for model definitions

The model can name tensor operations directly.

```fab
forward(layer: Transformer, x: Tensor) -> Tensor:
    h = rmsnorm(x, layer.input_norm)

    q = rope(h @ layer.wq)
    k = rope(h @ layer.wk)
    v = h @ layer.wv

    x = x + attention(q, k, v) @ layer.wo

    h = rmsnorm(x, layer.output_norm)

    return x + (silu(h @ layer.gate) * (h @ layer.up)) @ layer.down
```

The compiler should understand enough about these operations to perform:

- Operator fusion.
- Intermediate buffer elimination.
- Automatic parallelization.
- Tensor layout selection.
- Quantization-aware specialization.
- Automatic differentiation.
- Device placement.
- Memory lifetime analysis.

The mathematical definition remains readable even when its execution becomes extremely specialized.

## 6. Zig for low-level systems programming

The Zig sketch makes ownership of a page explicit.

```zig
const Page = struct {
    offset: u64,
    tokens: u32,
    references: u32,
};

fn allocatePage(pool: *PagePool) !Page {
    if (pool.available == 0)
        return error.OutOfMemory;

    return pool.take();
}
```

These language features motivated the runtime proposal.

- Explicit allocators.
- Slices.
- Error unions.
- Compile-time specialization.
- `defer` and `errdefer`.
- Predictable memory representation.
- No garbage collector.
- Relatively little syntactic noise.

## 7. Where Typed Forth could shine

Stack expressions become hard to follow with many live intermediates.
The proposal instead uses typed stack effects for kernel specialization.

```forth
: q4-decode
    load-packed
    unpack-int4
    apply-scales
    dot-product
    accumulate-f32
    store-result
;
```

Or a compilation pipeline.

```forth
: optimize-attention
    fuse-qkv
    tile-attention
    allocate-shared
    vectorize
    schedule
;
```

Typed stack effects could validate composition before emitting any machine code.

## 8. My preferred architecture

The original shortlist proposed four languages and a C interface.

| Language | Primary responsibility | Inspiration |
|---|---|---|
| **Fab** | Models, tensors, training, CPU and GPU kernels | Julia, ISPC, Chapel, Triton |
| **Zig** | Runtime, memory, hardware and data structures | Zig |
| **V** | Server, API, routing, CLI and downloads | V, Go |
| **Typed Forth** | Kernel composition and compiler metaprogramming | Forth |
| **C99** | ABI, reference implementations and external interfaces | C |

The design also borrowed Ada's synchronization model for Fab and the
runtime. See the [source map](../decisions.md#where-to-change-code) for
the layout that shipped.

## 9. The bigger opportunity for CFabric

The proposal centered on a **shared parallel tensor IR** inside CFabric.

```text
 Fab      Zig      V      Typed Forth      C99
  │        │       │           │            │
  └────────┴───────┴───────────┴────────────┘
                       │
              Typed operations
                       │
           Ownership and effects
                       │
             Parallel tensor IR
                       │
           Fusion and specialization
                       │
              Scheduling and tiling
                       │
             CFabric low-level IR
                       │
       ┌───────┬───────┬───────┬───────┐
     ARM64    x64    NVIDIA   AMD    Apple
```

The proposed IR would expose the same optimizations to each frontend.

- **Parallelism** through explicit independent operations.
- **Safety** through ownership, borrowing and checked synchronization.
- **Performance** through compile-time specialization and data-oriented layouts.
- **Portability** through hardware-independent computation.
- **Readability** through mathematical expressions and named operations.
- **Predictability** through explicit allocation and execution policies.

The [compiler roadmap](../cfabric.md#shared-vector-lowering) tracks
the shared optimizations relevant to CFLLM today.
