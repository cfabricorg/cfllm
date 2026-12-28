# V server and request scheduling

The first service milestone is a gateway with two remote pools behind one
OpenAI-compatible address. V owns the CLI, API semantics, request lifetimes,
routing, download jobs and training supervision. A [C99 transport](runtime.md#network-io)
owns sockets, TLS integration and incremental I/O. The same request interface
will later accept local model workers.

## Request path

1. **Admit.** Read bounded request data, validate fields and assign a request ID,
   generation and deadline. Keep messages and tools structured. Apply the
   [provider and effort rules](PLAN.md#serving-and-routing) before choosing a pool.
2. **Schedule.** Filter candidates by policy, capabilities and capacity. Reserve
   a slot in a bounded queue. If it is full, return an overload response with
   retry guidance. A local-only request must stay local even under overload.
3. **Dispatch.** A remote job gets one upstream connection. A local job goes
   to the selected device worker, which owns batch formation and the KV cache.
   Carry IDs and owned descriptors through channels. Keep model storage in the
   runtime. Use a fixed set of joined workers.
4. **Stream.** Decode fragmented upstream events, preserve tool deltas and
   usage, and cap per-client queued bytes. Pause reads where supported or
   cancel a stalled stream. Keep unrelated streams moving. Once a generation
   starts, keep it on its chosen worker.
5. **Finish.** One supervisor records the terminal outcome and releases the
   request slot after child tasks drain. Only that supervisor may publish the
   terminal event. A closed socket can prevent delivery to the client.

## Cancellation and shutdown

On a disconnect or deadline, stop admitting work for the request, signal its
children and suppress late output. Reserve queue space for cancellation and
completion even when ordinary admission is full. A local cancellation can
leave a [device lease](runtime.md#ownership-and-completion) outstanding.

During shutdown stop accepting requests, close admission queues, wake blocked
senders and receivers, drain completions and join workers. A restarted worker
gets a new generation. Reject stale replies. Keep health checks and retries
bounded. Use supervision and restart policies within the service. An Erlang
frontend or separate VM is unnecessary for this first deployment.

## Delivery and tests

| Step | Exit test |
|---|---|
| Bounded pool | With capacity one and two consumers, compare the exact set of request IDs with a serial run. Repeat with a slow consumer, producer failure and cancellation at each handoff. |
| Streaming gateway | Exercise two providers with incompatible effort settings. Cover split UTF-8, partial SSE events, upstream 429s, an early connection failure, a stalled reader and disconnect after the first token. |
| Model acquisition | Use a separate bounded download pool. Resume an interrupted pull, reject a changed revision or corrupt shard and restart offline. |
| Local dispatch | Compare one-worker replay with concurrent execution. Cancel during prefill and after submission. Require one terminal outcome and no premature page reuse. |
| Long-running service | Repeat overload, cancellation and shutdown. Track queued bytes, open files, outstanding jobs, retained memory and time to drain. Set limits before the run. |

## Why V is the first candidate

V expresses the queue and worker flow directly with `chan`, `select`, `spawn`
and `.wait()`. The choice depends on CFabric's implementation. The upstream
[V web framework](https://modules.vlang.io/veb.html) and Rust's
[Tokio stack](https://tokio.rs/) cannot be assumed to work with this compiler.

Disposable Linux ARM64 tests with CFabric 1.6.0 established the following.

- A producer and two joined V workers delivered all 32,768 IDs once through
  capacity-one queues. A separate `select` test observed a full queue and
  resumed after a receive.
- A C libevent server invoked a V callback for 4,096- and 4,097-byte POSTs.
  It returned the expected pool ID for each and sent a separate SSE completion
  about 100 ms later. This tested the callback boundary with a synthetic
  routing rule. It did not contact a model provider.
- The local V `net.http` client failed on `RTLD_NODELETE`. The `veb` SSE example
  failed on the C ABI for Zstandard's `Bounds` type. Keep the C transport
  available while these imports and the [V lifetime checks](cfabric.md#v-and-the-service-runtime)
  are developed.
- CFabric's Rust frontend accepted a `TcpListener` example through placeholders.
  The process opened no socket. A bounded-channel test failed the full,
  drain and resume sequence. Strict shim checking rejected both examples.
  These results concern the tested frontend only.
