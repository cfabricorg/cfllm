# Early language comparison

> Historical design notes. See the [implementation plan](../PLAN.md#language-choices) for current language choices.

I agree that the performance gap belongs in CFabric. If two languages express equivalent operations with equivalent memory and aliasing guarantees, they should ideally generate equivalent machine code.

I'd design CFLLM assuming we can improve **any frontend and backend in CFabric**, giving us complete freedom to choose languages based on expressiveness, readability and correctness.

## 1. Best language for each responsibility

| Responsibility | My choice | Alternative | Why |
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

I wouldn't actually introduce all these languages. I'd study what makes each one excellent and consolidate those ideas into a smaller set.

## 2. ISPC deserves serious consideration

For CPU kernels, I find ISPC considerably more expressive than ordinary C99.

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

The interesting concepts are:

- `uniform` values shared across lanes.
- `varying` values independent per lane.
- `foreach` expressing data parallelism.
- Explicit reductions.
- Automatic handling of partially occupied vectors.

These concepts would fit beautifully into Fab.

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

This is proposed syntax, but I think it's an excellent direction.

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

I'd borrow this concept for Fab.

```fab
protected Queue[T, capacity]:
    items: Ring[T, capacity]

    push(item: move T) when not items.full:
        items.append(item)

    pop() -> T when not items.empty:
        return items.remove_first()
```

The compiler and runtime would own the synchronization protocol.

This would eliminate considerable manual mutex, condition-variable and error-handling code.

## 5. Julia's expressiveness for model definitions

This is roughly how I would want to read a transformer implementation.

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

I would seriously consider Zig over C99 for memory management.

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

Things I particularly like about Zig include:

- Explicit allocators.
- Slices.
- Error unions.
- Compile-time specialization.
- `defer` and `errdefer`.
- Predictable memory representation.
- No garbage collector.
- Relatively little syntactic noise.

For an inference engine handling hundreds of gigabytes of memory, these properties are valuable.

## 7. Where Typed Forth could shine

I wouldn't write an entire transformer in Forth. Complex tensor expressions quickly become difficult to follow when many intermediate values occupy the stack.

However, Forth could be excellent for composing specialized kernels and compiler transformations.

For example, this conceptual dialect could describe a kernel specialization.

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

This could become a powerful internal metaprogramming language for CFabric itself.

## 8. My preferred architecture

After considering all of these, I would consolidate around **four languages plus C for interoperability**.

| Language | Primary responsibility | Inspiration |
|---|---|---|
| **Fab** | Models, tensors, training, CPU and GPU kernels | Julia, ISPC, Chapel, Triton |
| **Zig** | Runtime, memory, hardware and data structures | Zig |
| **V** | Server, API, routing, CLI and downloads | V, Go |
| **Typed Forth** | Kernel composition and compiler metaprogramming | Forth |
| **C99** | ABI, reference implementations and external interfaces | C |

I'd incorporate Ada's synchronization concepts into Fab and the runtime.

```text
cfllm/
├── api/                V
├── cli/                V
├── router/             V
├── hub/                V
├── runtime/            Zig
├── memory/             Zig
├── tokenizer/          Zig
├── formats/            Zig
├── models/             Fab
├── training/           Fab
├── kernels/
│   ├── generic/        Fab
│   ├── arm64/          Fab
│   ├── x64/            Fab
│   ├── cuda/           Fab
│   ├── hip/            Fab
│   └── metal/          Fab
├── optimizers/         Typed Forth
├── bindings/           C99
└── tests/
```

## 9. The bigger opportunity for CFabric

I think the most important architectural decision is introducing a **shared parallel tensor IR** inside CFabric.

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

Every frontend should be able to express the same underlying optimizations.

My ultimate goal would be to make the following properties part of the language:

- **Parallelism** through explicit independent operations.
- **Safety** through ownership, borrowing and checked synchronization.
- **Performance** through compile-time specialization and data-oriented layouts.
- **Portability** through hardware-independent computation.
- **Readability** through mathematical expressions and named operations.
- **Predictability** through explicit allocation and execution policies.

**If we are willing to invest in CFabric, I would make Fab the best language for accelerated numerical computing that we can design.** CFLLM would then become its flagship real-world application and benchmark suite.

That's a more ambitious project than building another inference engine, but potentially a much more valuable one.
