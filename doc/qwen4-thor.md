# Qwen4 throughput on Jetson AGX Thor

The [native decoder](../src/models/qwen4.c) runs all 40 target layers
with coherent host mappings, CFabric-generated CUDA kernels and CPU
control flow. The vLLM reference uses its own serving stack and DFlash2.

Check [current profile settings](qwen4.md) before repeating an older run.
The two four-worker profiles now use different DFlash2 budgets and
projection precision. A neural draft can use up to eight rows per CUDA
pass. [Chat retries](#verifying-longer-replies-and-preparing-the-default-header)
can verify up to 32 rows together. [Paired results](rules/XP.md#test-packed-projections-at-every-verification-width)
explain why the full checkpoint retains FP32 inputs. Use `--no-tensor-cores`
to reproduce Exuo's earlier FP32 measurements.

- For server capacity, compare [concurrent workers](#concurrent-request-workers)
  and [cold starts](#cold-starts-with-routed-experts).
- For a single request, separate [prompt latency](#prompt-latency-and-cuda-worker-time)
  from the [decode budget](#where-the-100-tokenss-budget-goes).
- For a kernel change, [reproduce the run](#reproduce) and compare
  [verification costs](#dflash2-verification) with [GPU traces](#what-the-gpu-trace-shows).

## Streaming chat on a shared Thor

Start Exuo with `./cfllm -p 9999 etc/qwen4-exuo.toml` and run the
[chat comparison](../tools/bench-qwen4-chat.py) from a second terminal.
The optional second port below serves a local vLLM model named `qwen4`.
The script sends the first 4,250 characters of this repository's README
to each loopback server as part of the document prompt.

```sh
python3 tools/bench-qwen4-chat.py 9999 8000
python3 tools/bench-qwen4-chat.py 9999 8000 --limit 8
```

Round zero warms each prompt. The next three rounds reverse server order
on each pass and keep one request in flight. First-token time ends at
the first nonempty text chunk. Total time ends at the SSE done marker.
The decode estimate counts all but the first token after that first
chunk, so chunking can affect it. Compare total time for the same
output length. A dash in the cache column means the server omitted the
count.

### Verifying longer replies and preparing the default header

Run the following on one Thor, with one streaming request in flight.
Use a fresh CFLLM server on 9999 for each build. Leave the vLLM
service on 8000 running. It reported `RadixArk/Qwen4-35B-A3B-NVFP4`.
CFLLM used the four-worker Exuo profile with the 82% routing policy,
142,742 target rows and 32,662 draft rows. The servers produced
different answers. vLLM did not report cached token counts.

```sh
python3 tools/bench-qwen4-chat.py 9999 8000 --limit 8
python3 tools/bench-qwen4-chat.py 9999 8000 --workload distinct --rounds 4
python3 tools/bench-qwen4-chat.py 9999 8000 --workload followup
python3 tools/bench-qwen4-chat.py 9999 8000
```

The [request samples](thor-exuo-history.csv) include warmup. Runs
`af0da08` and `3c3129d` matched on all 112 CFLLM output hashes and
token counts, including the opening turns. The table shows median
total milliseconds on `3c3129d`. For the rotation, rows 0–11 are
the first encounter with each question in that process. Rows 12–47
repeat them with alternating server order. All 48 reported the same
16 cached header tokens. Other workloads exclude round zero. The
follow-up row excludes the 48-token opener and includes early stops.

| Workload | CFLLM | vLLM | CFLLM within 200 ms | vLLM within 200 ms |
|---|---:|---:|---:|---:|
| Returning questions, 8 tokens | 94 | 162 | 12/12 | 9/12 |
| Rotation, first encounter, 8 tokens | 185 | 166 | 7/12 | 11/12 |
| Rotation, revisits, 8 tokens | 126 | 164 | 36/36 | 25/36 |
| Follow-ups, up to 8 tokens | 178 | 290 | 18/21 | 0/21 |
| Code, 128 tokens | 559 | 635 | 0/3 | 0/3 |
| Sky, 128 tokens | 541 | 1,088 | 0/3 | 0/3 |
| Sampled code, 96 tokens | 433 | 536 | 0/3 | 0/3 |
| Document, 64 tokens | 311 | 695 | 0/3 | 0/3 |

On the 36 revisits, keeping proposal IDs separately from decoder
checkpoints reduced the CFLLM median from 199 to 126 ms. The target
still processed the prompt after the header and verified the remaining
seven output tokens together. In the mixed run, the returning 128-token
answers took four target passes after the initial prediction. The
96-token seeded sample took three. See the [verification and rollback
rules](qwen4.md#speculative-decoding).

For a separate [one-pass comparison](thor-exuo-new-questions.csv), restart
CFLLM and warm both ports with one eight-token reply to “What are the
colors of the flag of Greece?” Use the benchmark client's
`request(port, question, 0, 8)` on the 24 questions in CSV order,
alternating which server goes first. These questions were new to this
test. Every answer used eight tokens. CFLLM took 80 ms to first text
and 186 ms total at the median. vLLM took 61 and 141 ms. CFLLM finished
16 of 24 within 200 ms. vLLM finished all 24 within 200 ms.
CFLLM matched the text hashes and
token counts of `6018e1a` on all 24.

The target still needed 56 verification passes on these questions.
Only five replies needed a single pass. Across the 24 requests,
CFLLM spent 2.14 s verifying and 0.29 s drafting. These sums exclude
prefill and single-token tails. Reducing the number or cost of target
passes matters most when no previous answer is available.

On round zero of the mixed run, the sky answer took 1.97 s on CFLLM
and 1.12 s on vLLM. The document had already appeared in the short
workload. CFLLM had evicted its full checkpoint and spent 5.23 s
processing 1,340 fresh tokens. The live
vLLM service returned its first text in 198 ms. Its cache state was
unknown.

The earlier mixed runs in the CSV isolate each step. Port 9999 ran the
new build and 9998 ran the previous one. Each comparison includes a
warmup and two measured rounds. All 12 pairs per comparison matched
on output hashes and lengths.

| Change | Previous | Example | Before, ms | After, ms |
|---|---|---|---:|---:|
| `78ce722` retains longer proposals | `6018e1a` | Sky | 2,149 | 931 |
| `41fc7b8` verifies up to 32 rows | `78ce722` | Code | 829 | 581 |
| `seeded` prototype before `313f146` | `41fc7b8` | Sampled code | 856 | 456 |

The [startup samples](thor-exuo-startup.csv) alternate process order
across four restarts per build. Compare `313f146` with the warmup
prototype in `af0da08`. Send fixture entries 1, 6 and 2 in that order,
using zero-based indices, greedy sampling and an eight-token limit.
Poll the listening socket every 100 ms. Median launch to readiness
rose from 2.01 to 2.16 s. First-request time to first text fell from
258 to 103 ms and total time from 378 to 194 ms. Three of four first
replies finished within 200 ms. All output hashes matched.

### Comparing both server orders

With the [draft refresh](speculation-thor.md#refreshing-a-partial-dflash2-draft-on-exuo)
in `822844e`, we repeated the comparison without the baseline server.
The [raw samples](thor-exuo-balanced.csv) include a first run of the
eight-token, distinct, follow-up and mixed workloads in that order.
Each ran for three measured rounds. CFLLM matched the output
hashes and token counts of `8db945e` on all 100 requests,
including warmup. The live vLLM server produced different answers.

The first run gave each distinct prompt the same server order every
round. With the client at `ca63b59`, restart CFLLM and warm both
servers with one eight-token reply to “How does rain form?” Then run

```sh
python3 tools/bench-qwen4-chat.py 9999 8000 --workload distinct --rounds 4
```

Each of the 12 questions goes first to each server twice. All 48 CFLLM
requests reused only the 16-token chat header. CFLLM first text took
62 ms at the median when sent first and 88 ms when sent second.
The table uses both orders for new questions (`balanced` in the CSV)
and the first run for other workloads. It shows median total time
in milliseconds and counts replies within 200 ms.

| Workload | CFLLM | vLLM | CFLLM within 200 ms | vLLM within 200 ms |
|---|---:|---:|---:|---:|
| Returning questions, 8 tokens | 77 | 123 | 12/12 | 9/12 |
| New questions, 8 tokens | 175 | 127 | 34/48 | 47/48 |
| Follow-ups, up to 8 tokens | 198 | 245 | 11/21 | 3/21 |
| Code, 128 tokens | 971 | 652 | 0/3 | 0/3 |
| Sky, 128 tokens | 1,869 | 1,192 | 0/3 | 0/3 |
| Sampled code, 96 tokens | 753 | 552 | 0/3 | 0/3 |
| Document, 64 tokens | 926 | 675 | 0/3 | 0/3 |

Follow-ups exclude the 48-token opening request. The document took
5.13 seconds to first text on its first CFLLM request. Later measured
document requests reused the entire prompt. Peak CFLLM RSS including
shared mappings was 22,758,288 KiB on the first run and 22,305,192 KiB
on the four-round comparison.

### Predicting the first token in a wide prompt block

On Thor, compare `49bbaa2` on 9999 with `8db945e` on 9998 and the
live vLLM server on 8000. Both CFLLM binaries use the four-worker
Exuo profile. Leave all three running between these commands.

```sh
python3 tools/bench-qwen4-chat.py 9999 9998 8000 --limit 8
python3 tools/bench-qwen4-chat.py 9999 9998 8000 --workload distinct
python3 tools/bench-qwen4-chat.py 9999 9998 8000 --workload followup
python3 tools/bench-qwen4-chat.py 9999 9998 8000
```

The [request samples](thor-exuo-prompt.csv) include warmup. The table
shows medians in milliseconds after warmup and counts replies within
200 ms. Each distinct input ran once. Follow-ups exclude the 48-token
opening turn. Both CFLLM versions returned identical text hashes and
token counts in all 76 pairs, including the longer requests and warmup.
vLLM generated different text and therefore saw different chat histories.

| Workload | Metric | Earlier CFLLM | New CFLLM | vLLM |
|---|---|---:|---:|---:|
| 12 new questions | First text | 90 | 62 | 71 |
| | Eight tokens | 180 | 164 | 146 |
| | Within 200 ms | 8 | 10 | 12 |
| 21 follow-ups | First text | 122 | 104 | 214 |
| | Entire reply | 212 | 179 | 265 |
| | Within 200 ms | 10 | 13 | 0 |
| 12 returning questions | Eight tokens | 55 | 49 | 130 |
| | Within 200 ms | 12 | 12 | 9 |

The new questions shared only the 16-token chat header. Processing
the remaining rows and first prediction together removed a trip through
all 40 layers. The two shortest follow-ups ended after two output
tokens on CFLLM. Returning questions already reused the full prompt
on both builds, so their timing differences reflect run variation.
Peak RSS including mapped weights was 22,809,256 KiB for the earlier
build and 22,804,276 KiB for the new build.

The four longer cases also hit the full CFLLM prompt after warmup.
Median totals for code, sky, sampled code and document were 0.948,
1.939, 0.919 and 1.222 seconds on the new build versus 0.670, 1.067,
0.586 and 0.727 on vLLM. The first document run after the follow-ups
reused just the header and took 4.825 seconds to first text on CFLLM.
Other jobs shared the machine and CPU load rose during the long run.

### A verified first block for returning chats

With CFLLM `222fa52`, each prompt slot can supply a first draft of
up to eight greedy IDs when a previous question returns. Every request
scores the first token again and verifies the draft on the target.
An eight-token limit leaves six guesses and one target bonus after
the first token. The matching drafts reduced the sky example from
three verification passes and a final target step to one pass.
A changed sample can still reject the draft.

Run the Exuo profile on port 9999 alongside the live vLLM server on
8000. This two-server run used five measured rounds after warmup.
The table shows median milliseconds for eight generated tokens.

```sh
python3 tools/bench-qwen4-chat.py 9999 8000 --limit 8 --rounds 5
```

| Alternating prompt | CFLLM first text | CFLLM total | vLLM first text | vLLM total |
|---|---:|---:|---:|---:|
| Code | 10.9 | 97.1 | 74.1 | 111.1 |
| Sky | 5.8 | 55.4 | 73.4 | 183.3 |
| Code, sampled | 11.7 | 92.9 | 77.0 | 114.4 |
| Document | 14.9 | 92.2 | 187.6 | 249.3 |

All 20 warm CFLLM requests finished in 52–104 ms. In a separate
three-server comparison using the default three measured rounds,
10 of 12 finished within 200 ms. Code took 278 ms and sky took
200.3 ms in the first measured round. The log shows 250 and 195 ms
in verification for those two requests. All four CFLLM medians
stayed under 100 ms in both runs.

These are total milliseconds from the three-server comparison. Run
the eight-token test, default output lengths and `--workload distinct`
in that order with ports `9999 9998 8000`. The two CFLLM versions
matched on prompt and completion counts and output hashes for all
44 requests. The [raw measurements](thor-exuo-reuse.csv) are labeled
`look` for two servers and `short-look`, `mixed-look` and `other-look`
for three. The CFLLM binaries used CFabric 1.6.0 on ARM64, with the
sibling checkout at `bafbe1034`. Peak process RSS including shared
mappings was 22,630,028 KiB for the baseline and 22,713,264 KiB
for the updated server. The live vLLM model and precision settings
are described [below](#earlier-streaming-comparison).

| Workload | Tokens | CFLLM `c17f697` | CFLLM `222fa52` | vLLM |
|---|---:|---:|---:|---:|
| Code | 8 | 316 | 54 | 122 |
| Sky | 8 | 348 | 93 | 195 |
| Code, sampled | 8 | 321 | 58 | 123 |
| Document | 8 | 212 | 73 | 275 |
| Code | 128 | 1,192 | 1,019 | 600 |
| Sky | 128 | 2,130 | 1,946 | 1,010 |
| Code, sampled | 96 | 960 | 755 | 528 |
| Document | 64 | 1,137 | 963 | 768 |
| Distinct questions | 8 | 240 | 192 | 130 |

Each distinct question reused just the 16-token header. Median time
to first text fell from 144 to 84 ms, compared with 66 ms for vLLM.
Six of the twelve eight-token replies finished within 200 ms, up from
one on the CFLLM baseline. All twelve vLLM replies met that threshold.
The long alternating cases still favor vLLM. A saved first block
only covers the beginning of each answer.

### Short replies before retaining the first draft

On the same Thor with CFabric 1.6.0, run the mixed benchmark with
`--limit 8` and then with default output limits. Insert port 9998
between 9999 and 8000 for a third server running `c17f697` with the same
Exuo profile. The updated server used `364c9eb`. The two CFLLM processes
and the existing vLLM service stayed up for the following commands too.

```sh
python3 tools/bench-qwen4-chat.py 9999 9998 8000 --workload distinct
python3 tools/bench-qwen4-chat.py 9999 9998 8000 --workload retry
python3 tools/bench-qwen4-chat.py 9999 9998 8000 --workload retry --limit 128
```

These are median milliseconds through the last SSE event. All 52
pairs of CFLLM replies, including warmups, matched in text hash, input
length and output length. The live vLLM service used the full NVFP4
model and sometimes generated different text. See the [request timings
and output hashes](thor-exuo-reuse.csv). CPU load and clocks varied.

| Workload | Output tokens | CFLLM `c17f697` | CFLLM `364c9eb` | vLLM |
|---|---:|---:|---:|---:|
| Alternating code | 8 | 321 | 94 | 138 |
| Alternating sky | 8 | 345 | 164 | 189 |
| Alternating code, sampled | 8 | 322 | 98 | 118 |
| Alternating document | 8 | 208 | 105 | 258 |
| Distinct short prompts | 8 | 229 | 181 | 130 |
| Immediate sky retry | 8 | 171 | 47 | 147 |
| Immediate sky retry | 128 | 1,884 | 705 | 1,111 |
| Alternating code | 128 | 1,245 | 1,035 | 793 |
| Alternating sky | 128 | 2,003 | 1,860 | 1,204 |
| Alternating code, sampled | 96 | 954 | 754 | 523 |
| Alternating document | 64 | 1,129 | 1,039 | 705 |

The three distinct inputs in the alternating run fit in a single
worker's prompt slots. The two code cases use the same input IDs.
The worker recomputed the output head from the final prompt row with
each request's sampling settings. All 12 warm eight-token replies
took 92–198 ms, with 5–12 ms median time to first text per case.
The first document request still took 5.57 s to first text after
reusing just 16 header tokens. Peak RSS including shared mappings
was 22,628,172 KiB on the earlier build and 22,662,360 KiB on the new one.

The distinct run sends [12 short prompts](../tests/data/bench-qwen4.jsonl)
once each, alternating server order. Its round column is the zero-based
input index. Every CFLLM request shared only the 16-token chat header.
First text took 79 ms at the median, down from 137 ms. Eight replies
finished within 200 ms, up from two. vLLM finished eleven within 200 ms
and did not report prefix counts.

A direct retry can use the immediately preceding turn for speculative
proposals. On the 128-token sky retry the target verified 111 guesses
and supplied 16 bonuses after the first token. The 16 target passes
took 692–721 ms across the three trials. Alternating questions prevent
that reuse. Long answers then spend most of their time verifying neural
drafts, and vLLM still finishes sooner.

In a separate run with high CPU load, `a5d6cbf` took 179–287 ms per
case at the median for the same alternating eight-token workload.
vLLM took 130–295 ms. The 200 ms result depends on available resources
and on which worker serves the request.

A two-server check of `8b25a58` just after testing the full MTP snapshot
took 25.95 s to warm the model. The first code request took 4.04 s
and the median sky reply still took 402 ms over three repetitions.
The process incurred over 2,000 major faults. Restarting the Exuo server
with the files resident brought model warmup down to 0.90 s. Across
five rounds, code, sky, sampled code and document medians were 133,
162, 136 and 136 ms respectively. vLLM took 116, 185, 115 and 248 ms.
The CSV marks these checks as `reload` and `resident`.

### Follow-up batching

Compare `8b25a58` on port 9999 with `364c9eb` on 9998. Each server
receives its own previous answers on fresh connections. The first
turn allows 48 tokens and each of seven follow-ups allows eight.
The second and third questions both stopped after two tokens.

```sh
python3 tools/bench-qwen4-chat.py 9999 9998 --workload followup --rounds 2
```

The previous schedule started with a partial tile to reach the next
multiple of eight. Starting a full block at the first new token removed
that pass on several turns. Across the 14 follow-ups after warmup,
median first text fell from 130 to 117 ms and median total time from
209 to 194 ms. All 24 pairs including warmup and opening turns matched
in token counts and output hashes. The `followup` rows in the
[raw data](thor-exuo-reuse.csv) use these two revisions.

### Earlier streaming comparison


These are median seconds on AGX Thor with CFabric 1.6.0. Both
CFLLM builds ran the same four-worker Exuo profile with the original
precision, routing and vocabulary budgets. The baseline used polling
on port 9998. For the default limits, we left all three servers running
and passed `9999 9998 8000` to the comparison script. The live vLLM
server ran RadixArk/Qwen4-35B-A3B-NVFP4 with DFlash2, FP8 KV and a 524,288-token
context. The vLLM startup log reported NVFP4 activations and weights
for routed experts, FP8 draft MLP projections and CUDA graphs. CFLLM
uses FP32 expert inputs and accumulators. The servers produced different
text. In the three-server comparison, CFLLM output hashes and token
counts matched the baseline in every round. Clocks and other users'
CPU activity were uncontrolled.

| Prompt | Output tokens | CFLLM `5a32cb9` | CFLLM `90626b0` | vLLM |
|---|---:|---:|---:|---:|
| Code | 128 | 1.196 | 1.111 | 0.630 |
| Sky | 128 | 2.082 | 2.021 | 1.429 |
| Code, sampled | 96 | 3.025 | 0.918 | 0.534 |
| Document after other chats | 64 | 6.189 | 1.135 | 0.673 |

The document followed three short requests in each round. The updated
worker reused 1,352 of 1,356 input tokens. It still took 5.587 seconds
to produce the first token with no cached prompt. The shorter prompts
had zero CFLLM cache hits. Peak process RSS including shared mappings
was 22,458,364 KiB for the baseline and 22,629,472 KiB for the updated
build. Sampling used temperature 0.6, top-k 20, top-p
0.95 and seed 42. The other cases used temperature zero.

On the document, median first-token time was 0.094 s with CFLLM and
0.198 s with vLLM. A separate two-server run with
`--limit 8` finished the cached document request in 0.215 s on CFLLM and
0.282 s on vLLM. At the longer output limit, vLLM finished sooner.
See the [individual samples](thor-exuo-chat.csv), including warmups.

The sampled speedup came from enabling DFlash2 with target-side
sampling. On the 96-token example the draft matched 80 of 104 proposals
across 15 target tiles. Greedy generation already used DFlash2.
For 128 tokens, the code prompt took 19 target passes and the sky
prompt took 44. In the first measured round, verification took 956 ms
on code and 1,837 ms on sky, versus 93 ms and 221 ms for drafting.
The [warm kernel breakdown](#where-the-100-tokenss-budget-goes)
shows the cost of the routed expert projections and recurrent layers
on each target pass.

### Prompt sizes

With packed projections, the 16, 24, 32, 40 and 48-row QKVZ grids
compiled to two through six HMMA instructions per loop on sm_110.
Offline `ptxas -arch=sm_110 -v` reported 38, 40, 40, 48 and 48 registers
respectively and no spills. Check packed projections, state and draft
features with `make check-qwen4-cuda check-qwen4-tiles check-dflash-window`.

### CPU contention

Pin all threads of the four-worker Exuo server to CPU 13 after startup,
send three
48-token greedy completions of `def fibonacci(n):`, then send five more
while one CPU-bound process shares that core. Release the core and
repeat three times. These are median output tokens/s, including prompt
time. All generated bytes matched. The first request after contention
can still use blocking waits until the next polling probe.

| Wait policy in launch order | Shared core | After contention |
|---|---:|---:|
| Auto | 101.0 | 113.6 |
| Poll | 66.2 | 119.6 |
| Auto | 99.6 | 118.4 |

### Sparse embedding reads

On a single client, generate four different prompts with
`" ".join(random.Random(seed).choices(words, k=345))`, using
`words = Path("README.md").read_text().split()`. Run each prompt twice
through `/v1/completions` with a one-token limit. Count major page faults
on the CFLLM process during the first pass. The second pass had zero
major faults in each trial.

| Seed | Prefetch | Tokens | Major faults | First pass | Repeat |
|---:|---|---:|---:|---:|---:|
| 553 | Off | 765 | 9,500 | 4.057 s | 2.904 s |
| 554 | On | 793 | 189 | 3.254 s | 2.991 s |
| 555 | On | 690 | 132 | 2.799 s | 2.618 s |
| 556 | Off | 764 | 7,338 | 3.784 s | 2.849 s |

Each pair used a fresh server with warm routed weights. Compare first
pass overhead within each pair. The prompts touched different pages,
and this test did not evict other users' data. The [four-client
experiment](rules/XP.md#prepare-sparse-descriptors-once-and-measure-page-advice-separately)
saw little change in elapsed time from page advice alone.

## PMAI README latency

Decode starts after token one. Output throughput also includes the time
spent reading the prompt. A single pmai turn can make several HTTP calls,
each with its own prompt. Use the client's elapsed time to compare turns.

On Thor, pmai 1.17.17 sent a greeting followed by a request for a
one-sentence README summary. The isolated test project held a 10.8 kB
README. The agent had file reading enabled, high effort and a fresh home
per run. Each run used a warmed four-worker Exuo server. The baseline
was `049fa55`. These are single observations including the pmai client.

| Server | Tool assignment | HTTP calls for both turns | Greeting | Summary |
|---|---|---:|---:|---:|
| Baseline | `--tool-agent qwen4` | 5 | 12.40 s | 59.88 s |
| Baseline | `--tool-agent -` | 3 | 7.29 s | 27.82 s |
| Updated | `--tool-agent -` | 3 | 6.88 s | 24.29 s |

All three runs read the file and returned identical visible answers. With a
separate tool agent, two calls after the read sent 4,722 and 4,715
prompt tokens. The instructions differed near the start. Only 608
tokens of the second prompt could be reused. With the updated server
and a single agent, the one pass over the file still took 21.74 s
before the first answer token. See [pmai setup](qwen4.md#chat-with-pmai).

### Server changes with fixed input

Replay the three single-agent requests over fresh loopback connections
with the same CFabric build (`5655b109c`). Start a warm server for each
session, in baseline, updated, updated, baseline order. The table shows
individual wall times through the last SSE event, excluding startup.
The streamed answers, reasoning, tool names, arguments and token counts
matched across all four sessions.

| Request | Input | Output | Baseline seconds | Updated seconds |
|---|---:|---:|---:|---:|
| Greeting | 1,090 | 31 | 7.22, 6.69 | 7.15, 6.81 |
| File call | 1,140 | 79 | 1.44, 1.38 | 1.36, 1.20 |
| Answer after reading | 4,691 | 74 | 26.24, 24.38 | 24.02, 22.86 |

The file call reused 1,121 tokens after the change, up from 1,088.
The answer still required 3,555 fresh tokens. The two requests together
averaged 26.72 s before and 24.71 s after. Clock speeds were uncontrolled.
This small sample only describes this workload.

To exercise reply reuse over HTTP, send the first two prompts from
[the follow-up test](#exuo-follow-up-latency-and-partial-tiles) with
`max_tokens` of 192 and 16 respectively. The second request reused
233 of 253 tokens, up from 40. Its wall time fell from 1.58 and 1.44 s
to 0.42 and 0.39 s. The outputs matched in both runs per build.

For sparse attention the host now ranks up to 4,096 nonnegative group
scores by stable radix sort. Equal scores retain group order and the
causal tail follows the best 512 groups. At 1,320 groups the selection
alone averaged 10 µs against 69 µs for the heap and sort over 200
alternating synthetic pairs. Keeping the sort in a separate stack frame
avoided spills in the ARM64 scatter loop. The index projection, score
reduction and attention arithmetic are unchanged.

### Sharing attention and batching prompt projections

The ARM64 CUDA prompt path now launches one grid across the whole
block for each residual mixer stage, grouped attention input projection,
output projection and shared expert stage. The scan still reuses the
same eight-row scratch in stream order. Each warp loads keys and values
for four adjacent query heads, retaining separate softmax states and
the original reduction order. Contiguous DFlash2 appends also share
projections. These changes require no additional device allocations.

On Thor, compare `fb470c7` with these changes using the
[three-request replay](#processing-24-prompt-tokens-together), CFabric
`5655b109c` and system-controlled clocks. Start a fresh warmed server
per column with `./cfllm -j 4 -p PORT etc/qwen4-exuo.toml`. HTTP times
include the last streaming event. All streamed choices and token counts
matched after removing generated tool call IDs. In each session the
three requests needed 1,380, 19 and 3,564 new prompt tokens.

| Seconds, in run order | Previous | Updated | Updated | Previous |
|---|---:|---:|---:|---:|
| Startup through listening | 2.049 | 1.988 | 2.048 | 2.138 |
| Greeting | 6.760 | 6.157 | 6.128 | 6.771 |
| File call | 1.641 | 1.618 | 1.644 | 1.545 |
| Answer | 17.532 | 15.645 | 15.654 | 16.528 |
| Of which, answer prefill | 16.490 | 14.632 | 14.633 | 15.561 |
| Of which, answer decode | 1.041 | 1.012 | 1.020 | 0.965 |
| Both turns excluding startup | 25.934 | 23.420 | 23.426 | 24.844 |

With two samples per build, median elapsed time fell from 25.39 to
23.42 s (7.7%). Prompt processing across the three calls fell from
22.20 to 20.17 s. Subsequent decode took 3.13 and 3.19 s respectively.
A separate run through pmai 1.17.17 with `--tool-agent - --effort high`
and file reading enabled took 6.21 s for `hi` and 17.45 s for
`sumarize the readme in one sentence`. The project held only the
10.8 kB radare2 README. The last call spent 14.66 s reading the prompt.

In the same server order, the slowest of four simultaneous clients
requesting the README excerpts below took 4.83, 4.77, 4.75 and 4.64 s
in the first round and 4.34, 4.33, 4.31 and 4.31 s on repeat. All eight
rounds processed 1,041 tokens and returned the same 32 tokens. Peak
process RSS including mapped files ranged from 21.59 to 21.60 GiB
for these rounds and 22.05 to 22.11 GiB for the two-turn replays.

For a one-worker Nsight Systems trace, send the first 1,050 characters
of the same README and then the whole file, allowing one output token
each. Measure between the first `cf_ple` of consecutive full 96-row
blocks with 39 routed layers and 30 recurrent layers. Each column
shows independent medians over 35 intervals.

| Per 96 tokens | Previous | Updated |
|---|---:|---:|
| Kernel launches | 5,418 | 974 |
| Interval | 405.74 ms | 360.76 ms |
| All kernels | 378.24 ms | 347.95 ms |
| Gaps between kernels | 26.89 ms | 14.83 ms |
| Attention scan | 36.16 ms | 25.83 ms |
| Attention merge | 5.19 ms | 5.17 ms |
| Residual update and normalization | 9.69 ms | 3.98 ms |
| Mixer down and injection | 28.69 ms | 23.72 ms |
| Mixer up and reduction | 8.43 ms | 6.34 ms |
| Expert gate and up | 96.44 ms | 96.81 ms |
| Expert down | 43.83 ms | 43.82 ms |

Across the captured portions, `tools/thor-waits.py --waits` matched
10,179 and 6,143 stream waits. The kernel spans were 14.918 and
13.250 s, including 1.098 and 0.608 s of gaps. Of the 13.161 and
12.000 s inside waits, just 10.1 and 6.2 ms followed the final kernel
of each wait. Host waits overlap device work.

To isolate the scan and merge, alternate launch order for ten samples
after two warmups, with twelve pairs per stream wait. For eight rows
ending at 2,048 dense keys, median time per pair fell from 595 to
457 µs. Gathering up to 2,049 keys at stride 37 modulo 4,091 took
632 and 481 µs. A single row with 128 keys took 16.1 and 18.2 µs.
Outputs matched byte for byte. Offline `ptxas -arch=sm_110 -v` reported
128 registers for `attention`, 96 for `promptproj`, 62 for `hcfull`
and 40 for `hctiled`, with no spills. Serving used the driver JIT.

### Processing up to 96 prompt tokens

The ARM64 Exuo Tensor Core path now processes up to twelve eight-token
tiles per layer, stopping at cache boundaries and before the last
prediction. The router can group four uses of an expert across those
tiles, preserving each token's selected experts and reduction order.
The host queues the residual mixers and projections for each tile on
the same worker stream. It waits once for all router scores or decay
inputs. Layers zero and one still normalize attention inputs on the
host in eight-row steps.

On Thor, replay the [same two pmai turns](#processing-24-prompt-tokens-together)
against `0c65ca3` and this version. Use CFabric `5655b109c`, the default
clock policy and a fresh warmed four-worker server per column. HTTP
times run through the final streaming event. All three responses matched
across the four sessions after removing generated tool call IDs. The
final call reused 1,432 of 4,996 tokens in each session.

| Seconds, in run order | 24 rows | Up to 96 | Up to 96 | 24 rows |
|---|---:|---:|---:|---:|
| Startup through listening | 2.019 | 2.108 | 1.990 | 2.050 |
| Greeting | 7.397 | 6.707 | 6.784 | 6.968 |
| File call | 1.675 | 1.673 | 1.683 | 1.557 |
| Answer | 19.203 | 17.662 | 17.417 | 17.985 |
| Of which, answer prefill | 18.161 | 16.581 | 16.446 | 17.020 |
| Both turns excluding startup | 28.274 | 26.042 | 25.884 | 26.510 |

With two samples per build, median elapsed time fell from 27.39 to
25.96 s (5.2%). Total prompt processing across the three calls fell
from 24.18 to 22.65 s. Subsequent decode took 3.14 and 3.25 s
respectively. The short file call needed only 19 new input tokens.
A separate run through pmai itself with `--tool-agent - --effort high`
took 6.86 s for the greeting and 19.45 s for the summary. Reading
the 3,564 new tokens on the final call accounted for 16.61 s.

For the four simultaneous README excerpts described below, in the same
server order, the slowest client in each first round took 5.37, 4.91,
4.77 and 4.91 s. The repeat rounds took 4.72, 4.39, 4.36 and 4.66 s.
All eight rounds processed 1,041 input tokens each and returned the
same 32 tokens. Peak process RSS including mapped files ranged from
21.49 to 21.59 GiB for these rounds and 22.04 to 22.10 GiB for the
two-turn replays.

For a 96-row block, the two 48-row projections make two logical
passes over the 48 MiB packed QKV and Z matrix per recurrent layer.
The 24-row path makes four. Each warp has six independent BF16 products
with FP32 accumulation. CFabric builds with three to five accumulator
slots use the 24-row kernel throughout. Older builds use `tiled`.
The output projection visits every four-token window for a 128-channel
strip in one launch. Offline `ptxas -arch=sm_110 -v` reported 48
registers for `prompt48` and 128 for `split24`. Both grouped expert
kernels used 64 registers on sm_110a. None spilled.

In separate one-worker Nsight Systems traces, send the first 1,050
characters of the README followed by the whole file as raw prompts,
each with one output token. Measure between the first `cf_ple` of
successive full blocks of the same size, keeping intervals with 39
routed layers and 30 recurrent layers. Divide 96-row times and counts
by four. The captures cover different portions of the prompts. Expert
groups count logical reads of gate, up and down weights. The timings
include the work of decoding and applying the weights.

| Median per 24 tokens | 24 rows, 124 intervals | 96 rows, 35 intervals |
|---|---:|---:|
| Routed expert groups | 2,625.5 | 2,024.25 |
| Expert gate and up | 23.26 ms | 24.38 ms |
| Expert down | 12.11 ms | 10.95 ms |
| Packed QKV and Z | 7.03 ms | 6.26 ms |
| Recurrent output projection | 7.68 ms | 6.81 ms |
| All kernels | 95.02 ms | 94.78 ms |
| Gaps between kernels | 9.37 ms | 7.93 ms |

### Processing 24 prompt tokens together

On ARM64 CUDA the standard Exuo profile groups three full tiles before
the next cache boundary. Each layer sees 24 positions before the next
layer starts. Routing still mixes experts in rank order, with up to four
positions sharing each expert weight load. The last layer only appends
KV and pooled keys. Later positions never consume that layer's outputs
for earlier tokens. DFlash2 still gets all five feature rows per token.
The final prediction and verification keep the eight-row schedule.

On Thor, capture the three streaming requests from pmai 1.17.17 with
`--tool-agent - --effort high`, the main agent, file reading and the
same 10.8 kB README. This run used a longer system prompt than the first
experiment above. Replay identical request bodies over fresh loopback
connections to each server. Use `./cfllm -j 4 -p PORT etc/qwen4-exuo.toml`
and CFabric `5655b109c`. Start a new server for each session with expert
warmup enabled. Compare `d9b38d7` with the wider schedule in both orders.
The system controlled GPU clocks.

| Seconds, in run order | Baseline | 24 rows | 24 rows | Baseline |
|---|---:|---:|---:|---:|
| Startup through listening | 2.110 | 1.958 | 2.080 | 2.227 |
| Greeting, 1,380 input tokens | 9.101 | 7.246 | 6.886 | 8.764 |
| File call, 19 fresh tokens | 1.647 | 1.649 | 1.575 | 1.571 |
| Answer, 3,564 fresh tokens | 24.353 | 18.246 | 17.742 | 22.901 |
| Of which, answer prefill | 23.313 | 17.282 | 16.772 | 21.924 |
| Of which, subsequent decode | 1.038 | 0.963 | 0.970 | 0.976 |
| Both turns excluding startup | 35.102 | 27.141 | 26.203 | 33.235 |

Across two samples per build, the median for the pair fell from 34.17
to 26.67 s. The summary alone took 25.24 and 19.61 s including the tool
call. These times include HTTP through the final event and exclude pmai
startup and file I/O. Both builds reused 1,432 of 4,996 tokens on the
last request. All streamed choices matched after removing tool call IDs.
The three calls generated 35, 70 and 60 tokens respectively.
A final run through pmai itself took 6.93 s for `hi` and 19.47 s for
`sumarize the readme in one sentence`, including 16.83 s processing
the last prompt. The project contained only the README.

For four simultaneous clients use 840-character excerpts at offsets
0, 100, 200 and 300 in the README. Send raw completions capped at
eight tokens each. The four requests processed 1,041 input tokens
and returned the same 32 tokens across builds. In the same server
order as above, the slowest client in each first round took 5.67, 4.75,
5.00 and 5.47 s. Repeating the round gave 5.34, 4.57, 4.55 and 5.32 s.
Peak process RSS ranged from 21.55 to 21.61 GiB including mapped files.

The packed QKV and Z projection reads 48 MiB of weights per layer for
24 tokens, down from three passes over the same matrix. Each warp has
three independent BF16 products with FP32 accumulators. The recurrent
kernel keeps state across all 24 positions. Its output projection
interleaves six four-token windows per 128 channels. These are logical
reads. The driver JITs CFabric PTX. Offline `ptxas -arch=sm_110 -v` used
40 registers for `promptqkv` and 128 for `split24`, with no spills.
An older CFabric without three accumulator slots uses `tiled` for QKV
and Z.

In separate one-worker Nsight Systems traces, send the first 1,050
and 2,070 characters of the README as raw prompts with one output
token. Measure complete intervals between consecutive `cf_ple` launches
within a request and discard the first. Normalize the baseline's
eight-row medians to 24 rows by multiplying by three. The traces covered
different parts of the prompts. Use these samples to locate costs and
the unprofiled replays above for wall time.

| Median per 24 tokens | Baseline, 56 intervals | Updated, 23 intervals |
|---|---:|---:|
| Routed expert groups | 3,543 | 2,746 |
| Packed QKV and Z | 19.23 ms | 7.45 ms |
| Recurrent output projection | 10.14 ms | 7.70 ms |
| All kernels | 121.65 ms | 87.40 ms |
| Gaps between kernels | 8.59 ms | 6.86 ms |

Run `make check-qwen4-cuda check-qwen4-tiles check-dflash-window` for
the projection, routing, state, logits and draft comparisons. To check a
block crossing the dense-to-sparse boundary, run the following command.

```sh
./build/qwen4-prefill-test "$HOME/.cache/vllmqwen/qwen4-exuo/target" --cuda --tensor-cores --boundary
```

## Exuo follow-up latency and partial tiles

On Thor with CFabric `5655b109c`, compare `c5d69f0` and `c3e2c99` in
old, new, new, old order. Start a fresh terminal session each time.
All four sessions returned identical text and 96 tokens per answer.
Sum the JSON timings for turns two and three, then average the two
sessions per build.

```sh
./cfllm --json --timings --dflash -n 96 chat etc/qwen4-exuo.toml <<'EOF'
Write a Python function to find the first unique element in a list. Include a short example.
Now write an equivalent in C.
Give me five tests for it.
/bye
EOF
```

| Follow-ups combined | Previous | With answer reuse |
|---|---:|---:|
| Fresh prompt tokens | 237 | 40 |
| Reused tokens | 192 | 389 |
| Prefill | 1.402 s | 0.332 s |
| Decode after first tokens | 2.741 s | 2.800 s |
| Wall time | 4.144 s | 3.131 s |

The terminal saves work when the new prompt contains the exact committed
answer tokens. HTTP workers at that revision cached prompts only. On 30 warm
clones of an eight-token prefix, median clone time fell from 4.68 to
1.92 ms with the Chapel CUDA copy into a reused decoder. Fresh destinations
still use a host copy.

The [mixed completion benchmark](../tools/bench-dflash-cuda.py) isolates
the CUDA projection change through `863e258`. Use `--model etc/qwen4-exuo.toml
--tensor-cores --repeat 2 --baseline PATH` with the `c5d69f0` binary.
Across ten prompts and 906 measured output tokens per mode, the target
alone reached 31.71 tok/s. DFlash2 reached 71.78 before and 71.95 after.
All counts and output hashes matched. The difference is too small to
establish a general decode speedup. The paired-channel kernel helps most
on long reductions for five to seven tokens, while most verification
passes use four or eight.

## Concurrent request workers

CFLLM `a94c3cd` uses four request workers by default. Each worker owns
one CUDA stream and private decoder state. All workers share the primary
context, the packed weight allocation and [validated expert views](rules/XP.md#publish-a-validated-expert-once-per-checkpoint).
The `-j` option overrides `workers` in the TOML `[server]` section.
Use `-j 1` for single-worker traces and for comparisons with older builds.

Since `f25a6ae`, every native CUDA request runs on a serving thread,
including with `-j 1`. The [same-core comparison](rules/XP.md#compare-the-startup-thread-with-a-serving-thread-on-the-same-core)
explains why the startup thread passes its warmed decoder to a worker.
The server leaves CPU placement to the OS.

Start these servers in separate terminals. The last command runs the
[concurrent benchmark](testing.md#benchmark-generation) from a third terminal.

```sh
./cfllm --warmup -j 1 -p 19971 etc/qwen4-exuo.toml
./cfllm --warmup -p 19974 etc/qwen4-exuo.toml
./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 2 -p 19971 -p 19974 qwen4
```

Four clients submit twelve greedy prompts covering code and prose,
requesting 48 tokens each. The benchmark divides actual output tokens
by the entire round's elapsed time, including prefill and queueing.
It checks each response against the first server's corresponding text
and token count. Round zero warms the servers. The measured rounds
alternate server order. Only one server receives traffic at a time.

To locate a slow completion, check `wall_s` by case in the JSON Lines
report. The request timer starts on a client thread and includes
server queueing. It excludes time waiting for a client to become free.

```sh
./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 3 -p 19971 -p 19974 qwen4 >requests.jsonl
```

The warm total divides all measured output tokens by total round time.
Report it alongside the median so that a stalled round remains visible.

| Workers | Round 1, tok/s | Round 2, tok/s | Warm median, tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 48.65 | 51.34 | 50.00 |
| 4 | 60.61 | 60.57 | 60.59 |

On Thor at `a94c3cd`, the four-worker default delivered 21% more
aggregate throughput. Each round returned 576 tokens per server.
All 24 measured prompt pairs matched. The rates below for individual
Fibonacci completions use one client and a different prompt mix.

For a single client talking to two four-worker servers, include at
least four warmup pairs so each worker can see the prompt. Start each
build on a different port with the same profile. This example alternates
request order and prints all 14 pairs, including warmup.

```sh
./tools/bench-qwen4.sh --pairs=14 19961 19962
```

Check text and token counts on each pair. Use rounds 4–13 for the
warm comparison. Restart the servers with the ports exchanged and
repeat. Plain `--pairs` retains the six-pair run for older comparisons.

## Cold starts with routed experts

CFLLM `a39f657` uses each layer's router count to prepare the CUDA target
experts on the CPU pool during `--warmup`. Both shipped Qwen4 profiles
enable this in `1965b1b`. Use `--no-warmup` to defer those reads until a
prompt selects an expert. One-shot generation ignores server warmup.

We compared `96063f7` with `a39f657` on Exuo, both with `--warmup`, eight
CPU threads and four request workers. Only one server ran at a time.
We copied the five target shards containing experts to private files
on the local NVMe drive. Before each cold launch we used
`POSIX_FADV_DONTNEED` on those copies only. Other files, including
sparse embedding shards, shared the normal cache. A cached launch
restarted the server immediately after that build's cold run.

Each round used the twelve prompts from the four-client benchmark
above. All 576 tokens per round matched the reference in text and count.
The times below are seconds. Ready measures process launch through the
listening message. Total includes startup and the first round.

| Launch order | Build | Ready | First round | Total | Second round |
| --- | --- | ---: | ---: | ---: | ---: |
| 1, cold | Parallel | 5.742 | 8.856 | 14.599 | 8.911 |
| 2, cached | Parallel | 1.369 | 8.640 | 10.009 | 8.139 |
| 3, cold | Reference | 11.447 | 10.635 | 22.082 | 8.302 |
| 4, cached | Reference | 1.226 | 8.668 | 9.894 | 7.922 |
| 5, cold | Reference | 15.255 | 11.588 | 26.843 | 8.148 |
| 6, cold | Parallel | 6.846 | 8.575 | 15.421 | 7.910 |

An earlier isolated cold reference launch took 2.853 s to listen and
28.009 s on the first round. This variation makes startup alone a poor
predictor of service latency. The two reversed cold comparisons cut
launch through first round by 34% and 43%. The cached pair took 0.115 s
longer with parallel preparation. These are small samples with different
disk and cache conditions.

On the original files after a full Qwen4 MTP run, the shipped Exuo
profile at `1965b1b` took 20.655 s to listen, 23.057 s for the first
round and 8.936 s for the second. The server recorded 1,944 major page
faults at readiness, 17,341 after the first round and 17,396 after the
second. Warming the target experts still leaves reads on the request
path. See the [page checks](rules/XP.md#measure-expert-reads-before-and-after-listening).

## Decoder reuse and DFlash2 fallback

We compared `514f46a` with `96063f7` using four HTTP workers per server.
The candidate reuses a cleared allocation per CUDA decoder and keeps
drafting after twelve or thirteen commits in eight tiles. See the
[experiment notes](rules/XP.md#check-serial-fallback-on-prompts-that-recover)
for isolated tests and the cost of retaining about 63 MiB per used worker.

Start the reference and candidate in separate terminals, then run the
client. For the second launch, switch from the full Qwen4 MTP checkpoint
back to Exuo and exchange the builds on the two ports.

```sh
./cfllm --warmup -p 19881 etc/qwen4-exuo.toml
./cfllm --warmup -p 19882 etc/qwen4-exuo.toml
./cfllm bench --warmup --raw --cases tests/data/bench-qwen4.jsonl -j 4 --repeat 3 -p 19881 -p 19882 qwen4 >requests.jsonl
```

The [rounds and request times](qwen4-workers-thor.csv) include warmup
as round zero. The last twelve columns give seconds per prompt. All 72
warm pairs matched text and token counts. Rates use total warm tokens
divided by elapsed round time. Each build returned 3,456 warm tokens.

| Warm samples | Reference tok/s | Candidate tok/s | Reference p95, s | Candidate p95, s |
| --- | ---: | ---: | ---: | ---: |
| Initial | 70.55 | 70.91 | 5.17 | 4.81 |
| After checkpoint switch | 66.91 | 69.91 | 5.53 | 4.84 |
| Combined | 68.68 | 70.40 | 5.39 | 4.81 |

Median latency for `Large language models can` fell from 5.27 to 3.91 s.
Across all prompts the median increased from 2.46 to 2.50 s. The earlier
36-second warm round did not recur. After the checkpoint switch the
candidate ran first and its round zero took 30.39 s. Its major page
fault count reached 13,050 by the end of that round and 13,076 by the
end of the run. The reference ran second and took 10.20 s for round zero.
Including both warmups gives 66.66 versus 52.04 tok/s. The servers share
the file cache, so these launches cannot isolate cold-start performance.

## Scratch allocation, packed lanes and DeltaNet scheduling

The [raw HTTP samples](qwen4-http-thor.csv) use the four-worker
procedure above on the shipped Exuo profile. The reference `34cfb79`
used CFabric from before the scratch and half-lane changes. Both
candidates included CFabric `29a37f648` and `452089bf3`. All 40 warm
pairs matched text and produced the same seven verification tiles,
with 40 of 45 proposals accepted. Rates are median HTTP output tokens/s.
The pre-rebase names `5b1ff8c` and `029722f` in the samples correspond
to `c77bb09` and `d2d5a21` respectively.

| Runs | CFLLM change | Reference | Candidate | Pairs won |
| --- | --- | ---: | ---: | ---: |
| `lanes-a`, `lanes-b` | `5b1ff8c` sized scratch and compiler changes | 93.66 | 95.06 | 13/20 |
| `overlap-a`, `overlap-b` | `029722f` also overlaps CPU rate and decay | 93.75 | 93.69 | 12/20 |

The first comparison delivered 61.55 → 66.36 aggregate tokens/s on
the four-client mix. Three warm rounds gave 58.53, 62.15 and 61.55
for the reference and 65.02, 66.36 and 66.43 for the candidate.
The second comparison was less stable. The reference delivered 53.62,
52.90 and 56.20 against 52.72, 15.77 and 62.97. In the slow round,
one completion spent 25.2 seconds on 35 serial fallback steps.

Repeating that second comparison with the ports and startup order
reversed gave 64.94, 65.82 and 65.94 for the reference against 70.05,
72.06 and 71.52 for the candidate. Across both launches, the six-round
median rose from 60.57 to 66.51 tokens/s. Including the stall, the
same 3,456 tokens took 58.235 s on the reference and 80.860 s on the
candidate, or 59.35 and 42.74 tokens/s overall. All 72 warm prompt
pairs matched. Use `--rounds 3` on the four-client command above with
both builds at the default four workers.

To isolate the scheduling change we restarted both builds with the
same optimized PTX and ran the four-client benchmark with `--rounds 3`.
The original schedule delivered 67.92, 70.90 and 72.14 tokens/s.
Overlapping rate and decay gave 68.87, 71.25 and 72.05. The stall did
not recur, and the per-process major fault counters stayed at one and
two during the warm rounds. This leaves the cause of the outlier open.
The [stage measurements](rules/XP.md#measure-both-sides-of-a-moved-stream-wait)
show where the host wait moved.

## Grouped experts and eight-token projections

CFLLM `28465ba` changes the [NVFP4 loop sizes](rules/XP.md#match-nvfp4-loop-unrolling-to-the-number-of-active-tokens),
aligns DFlash inputs and [splits wide projections](rules/XP.md#measure-the-distance-between-two-reads-of-a-projection)
across two groups of four tokens. Both CFLLM builds used the same Exuo profile,
CFabric `22197a3c0`, full target vocabulary and BF16 Tensor Core settings.
The four-token prompt `def fibonacci(n):` generated 48 tokens at
temperature zero. Each pair alternated request order. Each set discarded
one warmup pair and measured five pairs on loopback.

| Comparison | First server, HTTP tok/s | Second server, HTTP tok/s | Matching text |
| --- | ---: | ---: | ---: |
| CFLLM `f8fdd97` vs `28465ba` | 79.22 | 82.81 | 20/20 |
| CFLLM `28465ba` vs local vLLM | 85.72 | 137.37 | 2/5 |

The [raw samples](qwen4-http-thor.csv) label the four CFLLM sets
`strips-1` through `strips-4` and the separate reference set
`strips-vllm`. Server order reversed between CFLLM sets. The new build
won 19/20 pairs. Median server-side decode rose from 86.21 to 90.93
tokens/s. Both builds accepted 40 of 45 proposals in seven passes.
In three warm Nsight Systems runs, median decode time after the first
head reduction fell from 509.16 to 476.61 ms with 5,754 kernels per
decode on both builds.

An additional four warm pairs per case used the seven prompt and limit
combinations in the [verification width test](rules/XP.md#retune-verification-width-when-projection-costs-change).
All 28 pairs matched text. The new build won 19, including all eight
Fibonacci pairs. Results varied on other workloads. GCD and quicksort
each won two of four, and the sea poem averaged 29.68 and 30.24 tokens/s
because both builds switched to serial decoding.

## Packed Exuo results

CFLLM `7bf94c5` with CFabric `22197a3c0` ran the shipped profile on
Thor. The prompt was `def fibonacci(n):`, with temperature zero, one
client and 48 actual output tokens in every request. These are medians
of warm HTTP output tokens/s. Compare rates within each row.

| Comparison | First server | Second server | Matching text |
| --- | ---: | ---: | ---: |
| CFLLM `834aa07` vs `7bf94c5` | 62.69 | 82.12 | 10/10 |
| CFLLM `7bf94c5` vs local vLLM | 77.64 | 137.26 | 3/5 |

The [raw samples](qwen4-http-thor.csv) include a warmup pair for each
process launch. The `packed-a` and `packed-b` experiments reversed the
server order. CFLLM's median server-side decode rate increased from
66.02 to 88.61 tokens/s. Verification dropped from ten passes plus two
serial steps to seven passes and no serial steps. BF16 rounding changed
which proposals matched, so these numbers include both scheduling and
kernel changes. The [wider prompt comparison](rules/XP.md#retune-verification-width-when-projection-costs-change)
shows why the gain depends on draft acceptance.

For `packed-vllm`, start `./cfllm etc/qwen4-exuo.toml` and run
`./tools/bench-qwen4.sh --pairs 9999 8000` with the local Qwen4
reference on port 8000. This compares the two running configurations.
It does not establish equivalent model quality.

## Where the 100 tokens/s budget goes

On 2026-12-28 the live Qwen4 vLLM container and CFLLM used the same
Exuo target and draft directories. The reference ran the fast coding
profile with aligned routing, adaptive expert mass 82%, alternate projection
tiles and a verification cost setting of 4. CFLLM used all eight experts
in the baseline measurements. The shipped profiles now use the same
82% threshold as the adaptive runs. Use `--no-expert-mass` for all eight.
Neither the arithmetic nor the verification schedule is identical.

These are **HTTP output tokens/s** for one client, the four-token prompt
`def fibonacci(n):`, temperature zero and 48 actual output tokens. Each
line is a separate experiment. Figures are medians of five alternating
pairs after one warmup, with the observed range in parentheses. Compare
within a row because other GPU work and clocks varied between runs.

| Comparison | First server | Second server | Equal completion text |
|---|---:|---:|---:|
| Eight experts, `7f622b8` vs `b3d58e7` | 12.07 (7.06–18.79) | 21.16 (14.17–29.77) | 5/5 |
| Eight experts at `b3d58e7` vs vLLM | 29.85 (29.47–30.25) | 143.19 (127.84–160.26) | 0/5 |
| Same CFLLM binary, eight vs adaptive 82% | 21.91 (20.46–29.57) | 25.54 (23.80–35.89) | 0/5 |
| Adaptive 82% at `ee31134` vs vLLM | 34.71 (19.91–35.29) | 119.47 (90.86–139.97) | 2/5 |

The [raw HTTP samples](qwen4-http-thor.csv) include round zero, request
order, intermediate revisions and CFLLM phase timings. The `routing` pair
uses the adaptive patch on `3fe65df`, before a separate attention indexing
change. The two CFLLM revisions in the first row produced equal text and
the newer one won all five pairs. Enabling adaptive routing also won all
five of its pairs, but **changed the continuation** and the amount of work
the draft successfully predicted. Do a quality evaluation before deploying
that option. Matching this one prompt does not establish model parity.

With adaptive routing, CFLLM accepted 40 of 51 proposed IDs, issued four
corrections and three bonuses, and predicted the first token during prefill.
Eight draft blocks required 12 full verification tiles plus serial tails.
Three separate reference requests increased vLLM's accepted-token counter
by 42, 41 and 41 for 48 outputs apiece. The counts suggest that increasing
acceptance alone has limited upside on this prompt. The counters have
different handling of proposals beyond the output limit.

**The main cost is evaluating the target.** In the adaptive comparison
the median CFLLM draft took 185.0 ms and target verification took 1,115.7 ms.
At 100 output tokens/s the whole request has 480 ms. Even ignoring prompt
and transport time, the current draft leaves at most 295 ms for verification.
At 200 tokens/s only 55 ms remain. Cutting draft time alone cannot close
either gap.

### What the GPU trace shows

Use a fresh CLI process to reproduce the trace. The first-to-last kernel
interval includes prefill, page faults and CPU work between kernels.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none -o build/q4-trace \
  ./cfllm --cuda --no-tensor-cores --dflash --expert-mass 82 -n 48 run etc/qwen4-exuo.toml 'def fibonacci(n):'
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum build/q4-trace.nsys-rep
```

| Revision and workload | Kernels | Host waits | Sum of kernels, ms | First to last, ms |
|---|---:|---:|---:|---:|
| `7f622b8`, eight experts, 32 outputs | 10,114 | 10,114 | 1,067.5 | 2,239.7 |
| `52e5746`, eight experts, 32 outputs | 10,924 | 5,467 | 904.5 | 2,415.6 |
| `1b18c97`, eight experts, 32 outputs | 9,304 | 4,657 | 1,332.1 | 7,650.1 |
| `f4bde2d`, eight experts, 32 outputs | 9,384 | 3,957 | 822.3 | 3,107.4 |
| `b3d58e7`, eight experts, 32 outputs | 9,584 | 4,057 | 878.6 | 1,484.4 |
| `ee31134`, adaptive 82%, 48 outputs | 15,343 | 6,392 | 1,216.1 | 2,993.8 |

The first run used device-wide waits. Subsequent runs used the worker
stream. The four-step DeltaNet kernel removed 1,620 launches and 810
waits in the 32-output trace. Waiting on the host overlaps GPU execution.
In the slow `1b18c97` sample, the delay from the first host launch after
each wait to kernel start summed to 5.40 seconds. These single traces
show the amount of work and the effect of contention. Use the paired
HTTP measurements to judge throughput.

In the 48-output trace, CFabric named all the entry points `cf_k_0`.
Grouping the SQLite kernel records by register count and grid size put
568 ms in four-row BF16 projections (64 registers) and 106 ms in scalar
BF16 projections (39). The 40-register NVFP4 launches with 4,096 and
16,384 blocks accounted for another 410 ms. This excludes ambiguous
1,024-block launches. Recheck these signatures after recompiling. A
second of projection work is already more than the entire 480 ms budget
in this trace. The next experiments should focus on weight reuse across
verification rows and the cost of unpacking and multiplying routed weights.

`make bench-qgpu` measures synchronous calls with resident synthetic
inputs. Hoisting row bases in `696afe5` reduced median four-row BF16
8,192 × 2,048 time from 222.98 to 190.92 µs and the three routed NVFP4
projections from 952.72 to 848.32 µs. These are medians of seven process
samples per variant. The [kernel samples](qwen4-kernels-thor.csv) show
the variability. Always rerun the model after a kernel change.

## Reproduce

Build from the repository root with the sibling CFabric checkout. The
benchmark uses curl, jq and awk. It sends fixed prompts to the specified
loopback ports and leaves servers and caches running.

```sh
../cfabric/cfpkg build
make check-qwen4-cuda check-qwen4-prefill check-qwen4-verify
./tests/dflash.sh --cuda
./cfllm --no-tensor-cores --no-expert-mass --draft-vocab 142742 -p 8184 etc/qwen4-exuo.toml
# In another terminal, with an existing vLLM Qwen4 reference on 8000
./tools/bench-qwen4.sh 8184 8000
# For the adaptive comparison above, launch this server on a free port
./cfllm --no-tensor-cores --draft-vocab 142742 -p 8185 etc/qwen4-exuo.toml
# In another terminal
./tools/bench-qwen4.sh --pairs 8185 8000
```

The client divides the actual completion token count by HTTP elapsed time.
The server also reports prompt tokens through the first generated token
(prefill) and subsequent generated tokens divided by the interval from first
to last generated token (decode). Decode is undefined for fewer than two
outputs. Use the client number for comparisons between servers.

## Native prefill and sampled decoding

On Thor with the Exuo snapshot, the following medians cover three trials
per path. Each row measures a separate change. Device load can affect results.

| Workload | Before, tok/s | After, tok/s |
|---|---:|---:|
| Warm 16-token prefill, serial vs four-row CUDA projections | 19.45 | 28.95 |
| Sampled decode, full sort vs bounded top-k | 13.05 | 17.08 |
| Same sampled run, output including prefill | 11.01 | 13.81 |

`make check-qwen4-prefill` compares consecutive prompt positions with
single-token teacher forcing in the same process. It times evaluation through
the final logits, excluding tokenization and state allocation. It compares all
logits and persistent state after each chunk, and checks draft features for
chunks of one to four positions. For CPU coverage, run
`./build/qwen4-prefill-test "$HOME/.cache/vllmqwen/qwen4-exuo/target"`.
The four-row kernel shares BF16 weights. CUDA batches routed experts
across rows and advances each recurrent row in time order in registers.

The sampling comparison alternated builds of `1ff740c` and `c902941`.
Copy `etc/qwen4-exuo.toml` to `build/sample.toml` and set temperature to
0.8, seed to 42, top_k to 20 and top_p to 0.95 in the sampling section.
Run `./cfllm --cuda -n 32 run build/sample.toml 'The capital of France is'`.
All six continuations matched byte for byte. Greedy decoding skips this
selection step. Setting top_k to zero retains the full vocabulary sort.

## Earlier HTTP baseline before batched prefill

One warm sequential pass on 2026-12-28 with the Exuo profile on both
servers, temperature zero, no cache resets and no other benchmark clients
started by this script. The model was already loaded. These numbers include
prompt processing and transport. They describe this run only.

| Case | Input | Output | CFLLM output tok/s | vLLM output tok/s | CFLLM decode tok/s |
|---|---:|---:|---:|---:|---:|
| France | 5 | 12 | 11.91 | 66.05 | 18.44 |
| France repeated | 5 | 12 | 14.42 | 59.37 | 19.07 |
| Poem | 9 | 48 | 16.10 | 64.10 | 18.68 |
| Fibonacci | 4 | 48 | 17.35 | 129.06 | 18.37 |
| Planet | 8 | 48 | 16.32 | 86.76 | 18.68 |
| Fibonacci repeated | 4 | 48 | 17.20 | 135.24 | 18.18 |

Every pair of complete continuations differed. For the France case both
began with “ Paris. The capital of France is not” before choosing different
cities. This comparison measures throughput under the same request settings.
It does not establish model parity, isolate GPU kernel speeds or quantify
the benefit of speculation. Cold weights and unseen expert routes can reduce
throughput substantially. Repeat across fresh processes and report medians
before treating a difference as a regression.

## DFlash2 verification

The [draft](../src/models/dflash.c) uses the matching five-layer BF16
checkpoint, the target embedding and the target vocabulary head. The
configured target IDs 19, 23, 27, 31 and 35 supply the **next** attention
inputs at layers 20, 24, 28, 32 and 36. Each position contributes five
2,048-element streams to the context projection. Draft KV is per request.
The model sees one committed anchor followed by at most seven mask tokens.
Its grouped convolutions, causal attention and SwiGLU produce a candidate
set for each mask. The greedy selector scores the top 16 with the actual
predecessor token.

The [generation loop](../src/models/qgenerate.c) lets the target decide
every output ID. CUDA verifies an anchor and up to seven guesses per
tile. A short first pass can skip the rest of the draft on rejection.
At the first disagreement, emit the correction and discard the remaining
guesses. A full match can supply a bonus. The output budget, context
boundary and both stop tokens still apply.

For five to eight rows, each worker can keep the final DeltaNet matrices
and convolution histories in a spare buffer. A full match swaps the
buffer into the request. A rejection replays just the committed rows
against the original state. Short tiles and workers without a spare
commit the anchor in place and replay accepted rows after it. The spare
is allocated on first use and costs 62.8 MiB per worker. The replay
record holds up to eight rows per layer.

Rejection restores the PLE ring and previous token IDs. KV slots beyond
the committed length stay invisible and are overwritten on reuse. Draft
and target share a tile of logits. The
[forced-rejection test](../tests/qwen4-verify.c) checks predictions, logits,
taps, live KV, recurrence, convolution history and PLE against serial steps.

Use these commands for paired local measurements. The server accepts the
same flag. Positive temperatures with more than one candidate bypass the
greedy verifier.

```sh
./cfllm --cuda --no-dflash -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
./cfllm --cuda --dflash -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
./cfllm --cuda --no-dflash -n 24 run etc/qwen4-exuo.toml 'The capital of France is'
./cfllm --cuda --dflash -n 24 run etc/qwen4-exuo.toml 'The capital of France is'
```

### Paired results on Exuo

[Raw samples](dflash-thor.csv) cover one request at a time at CFLLM
`f7f4189` with CFabric `7a487ba8`. Each prompt had one discarded warmup
pair, followed by five pairs of fresh processes alternating which mode ran
first. Every pair produced identical output bytes. The table shows medians
in tokens/s. Output includes prefill. Both rates exclude model loading.
These are CLI measurements, separate from the server comparison above.

| Prompt | Generated | Decode, target | Decode, DFlash2 | Output, target | Output, DFlash2 |
|---|---:|---:|---:|---:|---:|
| Fibonacci | 32 | 16.95 | 19.65 | 14.19 | 16.14 |
| France | 24 | 11.28 | 13.45 | 9.21 | 11.04 |

The system was shared, clocks varied, and local checks overlapped the
last France pair. DFlash2 decode ranged from 5.80 to 19.93 tokens/s on
Fibonacci and 4.27 to 14.38 on France. It won three of five pairs per
prompt. Repeat on an idle device before using these differences for
dispatch decisions. The measurements predate further expert batching.

On Fibonacci, 25 of 36 proposals were accepted. Three corrections, three
bonuses and the token predicted at prefill account for the rest. The
median target verification time was 1,435.6 ms and the median draft time
was 148.1 ms, including accepted context updates. To reach 200 decode
tokens/s the entire 31-token interval after prefill must fit in 155 ms.
The current implementation misses that budget even with free drafting.

## What to do next

1. **Find the first divergent logit.** Feed identical token IDs to both
   decoders, including the shared France prefix. Record top logits, their
   margins, selected expert IDs and per-layer errors. Compare the FP32
   activation path with the reference rounding and quantization choices.
   Preserve the scalar and CPU comparisons when changing kernels.
2. **Share routed weights across rows.** Group expert assignments by ID.
   Test widths 1, 2, 4 and 8 against serial
   teacher-forced logits, attention masks and recurrent state. Measure
   committed tokens per second including cache rollback. A loop around
   the current single-token step repeats all weight reads.
3. **Reduce CPU round trips.** The recurrent and expert projections now
   share streams with their consumers. Measure normalization, residual
   updates and routing between the remaining stream waits. Evaluate a
   device-resident top-k against the current CPU selection and tie order.
4. **Choose verification width from measured costs.** Compare actual
   committed tokens per millisecond at each width. Include the draft,
   correction and replay costs. At a goal of 200 tokens/s, a four-row
   verification tile has at most 20 ms including its share of drafting
   and delivery. A typical tile with three commits has only 15 ms.

## Mixer and grouped projection measurements

For greedy Exuo CUDA generation, each of the 40 layers runs two
hyper-connection mixers. At `34d2e08` the down and injection projections,
SiLU, up projection and stream mixing share one stream wait per mixer.
This removes 80 host waits per target pass. SiLU uses the same approximate
CUDA base-two exponential as gate mixing. Individual FP32 outputs may differ
slightly from CPU SiLU. Injection stays linear.

At `3878ebb` one grid covers two to four independent BF16 matrices sharing
an input for single-row decode and four-row verification. Warps select a
matrix from cumulative row counts. Short tails retain the queued dispatch.
The synthetic group test compares every output bit with separate projections.

Three alternating CLI pairs on Thor used all eight experts and the same
four-token prompt. Each process generated 32 tokens. The comparison spans
the mixer and grouped projections as well as intervening draft scheduling
and index scoring changes. The latter two paths are inactive for this short
target-only request. Every pair produced identical completion bytes.

| Trial | First build | Before decode | After decode | Before output | After output |
|---|---|---:|---:|---:|---:|
| 1 | Before | 21.68 | 22.43 | 17.00 | 18.20 |
| 2 | After | 21.57 | 23.17 | 17.60 | 18.68 |
| 3 | Before | 21.03 | 23.03 | 17.38 | 18.61 |

All rates are tok/s. Output includes prefill. A separate DFlash2 run on
the new build matched the output and reached 31.25 decode and 23.88 output
tok/s. Two successive target-only HTTP requests to a freshly started server
delivered 18.01 and 25.90 output tok/s including transport.

```sh
../cfabric/cfpkg build
./cfllm --cuda --no-dflash -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
./cfllm --cuda --dflash -n 32 run etc/qwen4-exuo.toml 'def fibonacci(n):'
```

Check GPU utilization before each run. With another server actively using
the GPU, a separate 24-token mixer comparison measured median decode of
5.70 before and 6.88 after. Those samples have different contention and
lengths from the table. The packed E2M1 register unpacker in CFabric was
tested independently. Its expert kernel variant gave inconsistent results
so the production expert kernel retains table loads.

## Prompt latency and CUDA worker time

The CPU worker normally polls the CUDA stream to minimize wakeup delays.
The Exuo profile exposes `[snapshot].cuda_blocking` for machines where
freeing the CPU core matters more. On Thor, two alternating pairs with a
160-token prompt and one generated token gave these results. CPU percent
covers the entire CLI process including startup. Prefill runs from the
beginning of prompt evaluation through the first token.

| CUDA blocking | CPU, one core | Prefill, tok/s | Time to first token, s |
|---|---:|---:|---:|
| false | 99%, 99% | 47.63, 48.40 | 3.36, 3.31 |
| true | 46%, 45% | 39.97, 40.41 | 4.00, 3.96 |

To repeat, use a copy of the Exuo profile for each value and run this
command in Bash. Both modes generated identical bytes in this test.

```sh
/usr/bin/time -f 'real %e user %U sys %S cpu %P' ./cfllm --cuda -n 1 run etc/qwen4-exuo.toml "$(printf ' apple%.0s' {1..160})"
```

With DFlash2, `./tests/dflash-cache.sh` measured a 211-token chat prompt
with an eight-token answer. Reusing the 196-token tool template reduced
fresh work to 15 tokens and time to first token from about 6.51 s to
0.45 s. The cold and warm messages matched after an intervening different
user turn. Changing the tool name forced a miss. These are measurements of
one repeated template. New prompts still require full target evaluation.

The draft projects the last 2,048 prompt positions plus any partial tile
and preserves a separate live window at a reusable template boundary.
`make check-dflash-window` compares draft predictions and final projection
logits with full evaluation on synthetic features across both boundaries.
