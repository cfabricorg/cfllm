# C99 runtime and hardware interfaces

This is a **proposed C ABI and ownership contract**. The current
[server](server.md#current-implementation) handles a connection per
worker. For the actual synchronization points in model code see
[the parallelism audit](parallelism.md).

C99 owns OS and driver resources and provides independent scalar
references for [Chapel operations](chapel.md). The design below keeps
storage alive when a client leaves before device work completes.

## Interface and ownership

Use opaque handles for sessions, requests, mappings, device buffers and
completion events. Each call declares which arguments it borrows, retains,
transfers or returns, including what happens on failure. Keep callbacks valid
through the last possible completion. Report errors to the caller without
unwinding across the ABI.

| Boundary | Data passed | Lifetime |
|---|---|---|
| Transport to scheduler | Request ID, generation and bounded byte spans | Copy or transfer ownership before queuing data that outlives the read callback. |
| Scheduler to device worker | Model and adapter IDs, token spans, deadline and cancellation handle | Transfer an owned job descriptor on successful admission. Rejection leaves ownership with the caller. |
| Runtime to Chapel | Allocation identity, offset, byte extent, element type, shape, strides, alignment, memory space and access mode | Bind a checked view for each reader or exclusive writer. Retain the backing allocation until its last use. |
| Device to runtime | Completion handle, generation and status | Consume each completion once, retire its leases and discard stale output. |

## Network I/O

For an event-driven design, evaluate an installed [libevent HTTP server](https://libevent.org/doc/http_8h.html)
and [libcurl multi](https://curl.se/libcurl/c/libcurl-multi.html) for outbound
requests. Integrate socket readiness and timers with the same event loop.
Keep model loading, decoding and device waits off the I/O thread. Bound
headers, bodies, connections and pending writes independently. Enable TLS
termination and authentication according to the [gateway policy](PLAN.md#serving-and-routing).

In the tested CFabric runtime, `src/runtime/http/http_core.c` reads into
a 4 KiB request buffer and the handler returns a complete JSON string.
The gateway needs incremental input and an SSE writer. A Linux ARM64
libevent probe used epoll and accepted four concurrent 1 MiB POSTs from
libcurl multi. Every client received its first event before any stream ended.
The 250 ms gap was an artificial timer. TLS and sustained load remain untested.

## Large files and device placement

1. Map each immutable model shard read-only. Retain the mapping while any
   view refers to it. Validate [byte ranges and formats](safety.md#byte-ranges)
   before creating typed views. Avoid copying a whole shard into a request.
2. Plan packing, device storage, KV capacity, scratch and headroom before
   admission. A host mapping establishes a CPU address. Check the device's
   access and alignment requirements separately. Record any registration,
   staging, copies or layout conversion.
3. Pack once per source revision, encoding, layout and target. Keep weights
   and intermediate results resident through steady-state decoding. Delay
   eviction until outstanding readers finish.
4. Begin with whole-model placement. For a sharded model, budget transfers,
   respect producer and consumer ordering, and compare with a single-device
   reference. Fail one transfer deliberately and verify cleanup.

A temporary CPU probe read a marker at offset 5 GiB from a sparse file.
This verified large offsets on that host. Measure cold loading, page faults,
resident memory and device transfer costs on real shards separately.

## Ownership and completion

In this design one worker owns each device's queue, batch slots, page table and context.
Keep a persistent CPU pool with one shared thread budget. The worker forms
batches using bounded prefill chunks and active decode slots. The
[kernel schedule](chapel.md#target-dependent-parallelism) determines how
individual operations use lanes, tiles and workgroups.

A submission transfers its input and output leases to a completion event.
On success, release them after the final reader finishes. If submission
fails before the device takes ownership, return them immediately. If device
state is uncertain, quarantine the affected allocations until teardown
establishes that reuse is safe.

For example, disconnect a client after dispatching generation 7. Stop its
stream and cancel pending work. Keep its KV pages reserved until the last
event completes. A later request can reuse the slot with a new generation.
A delayed result for generation 7 cannot publish into that new stream.
Test duplicate and out-of-order completions and compare lease counts before
admission and after drain.
