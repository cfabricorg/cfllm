# C server and request scheduling

For commands and supported endpoints, see [serving](serving.md) and
[the HTTP API](api.md). This page separates the current request path
from the proposed scheduler.

## Current implementation

The [C gateway](../src/gateway.c) listens on loopback with a fixed set
of POSIX threads. Each worker handles one connection at a time. The
[profile](serving.md#local-profiles) selects what happens after parsing.

| Mode | Request path |
|---|---|
| Local model | [Local handlers](../src/local.c) dispatch to the model. Cache ownership and batching depend on the backend. See [workers](serving.md#server-workers) and [shared waits](parallelism.md#request-path-and-waits-shared-by-multiple-kernels). |
| Port pool | The [routing policy](../src/route.c) selects an upstream port. The gateway relays traffic over sockets. A System One request can use the decision bridge. |
| Named backends | The [provider router](../src/providers.c) uses libcurl and the configured [aliases and fallback rules](gemma-specialization.md#route-requests-with-the-auto-model). |

The optional [catalog router](serving.md#discover-or-supervise-providers)
starts through [a separate entry point](../src/router.h). It can
[manage worker processes](../tools/router/workers.py) or attach to servers
already running. Each native worker process still owns its model.

Use [worker checks](../tests/workers.sh) for concurrency and
[provider tests](../tests/providers.py) for streaming and fallback.

## Request path

The remaining sections describe the proposed scheduler, its
[ownership contract](runtime.md) and acceptance tests.

1. **Admit.** Read bounded request data, validate fields and assign a request ID,
   generation and deadline. Keep messages and tools structured. Apply the
   [provider and effort rules](PLAN.md#serving-and-routing) before choosing a pool.
2. **Schedule.** Filter candidates by policy, capabilities and capacity. Reserve
   a slot in a bounded queue. If it is full, return an overload response with
   retry guidance. A local-only request must stay local even under overload.
3. **Dispatch.** A remote job gets one upstream connection. A local job goes
   to the selected device worker, which owns batch formation and the KV cache.
   Carry IDs and owned descriptors through bounded queues. Keep model storage in the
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
