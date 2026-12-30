# Building a custom kernel for sm_70

A guide to writing a CUDA kernel for the Tesla V100 (Volta, compute capability 7.0) that survives contact with a
real model server. It is the long form of
[part 7 of the front page](../index.md#part-7-how-to-build-a-custom-kernel-for-sm_70).

The rules come from the kernel notes kept during these builds. The full texts, with their sources, are in this
repository:

- [research/kernels/KERNEL-RESEARCH-CLAUDE-NOTES.md](../research/kernels/KERNEL-RESEARCH-CLAUDE-NOTES.md): the
  twelve binding rules, each with its source;
- [research/kernels/KERNEL-RESEARCH-EXPLAINER.md](../research/kernels/KERNEL-RESEARCH-EXPLAINER.md): the same
  ground in plain terms, with a glossary;
- [research/kernels/KERNEL-RESEARCH-REPORT.md](../research/kernels/KERNEL-RESEARCH-REPORT.md): the survey, with
  its reference list.

Rows marked **KernelBench** come from [kernelbench.com](https://github.com/Infatoshi/kernelbench.com) by Elliot Arledge,
where many AI models each write the same hard GPU kernels and every result is published with its audit. All of its figures
are UPSTREAM and from newer cards (mostly one RTX PRO 6000 Blackwell). They say what goes wrong and what pays; none is a
speed to expect from a V100. What we took and what we left is in
[the last section](#one-kernel-for-a-whole-step-what-kernelbench-adds).

A kernel here means a program launched onto the card. A decode round of DeepSeek-V4.1-Flash on the eight-card build
ran about 2,089 of them (MEASURED by profile, 2026-11-03, the kernel notes).

## Step 1. Size it before you build it

Two numbers decide whether an idea is worth a day.

**Bytes over bandwidth.** A V100-SXM2 has 900 GB/s of HBM2 on its data sheet. Measured ceilings are lower:
879 GB/s read and 822 GB/s copy, and about 720 GB/s for the best dense matrix-times-vector kernel (all UPSTREAM,
[v100-skinny](https://github.com/dnv2003/v100-skinny)). A kernel that must read B bytes cannot finish in less than
B / 720 GB/s. Compute that first.

**FLOPs over tensor throughput.** The FP16 tensor cores give about 125 TFLOPS at the full 1,530 MHz clock
(published). Divide: the card needs about 139 floating-point operations per byte delivered to keep its tensor
cores busy. A matrix-times-M-rows multiply does about `2 x M / (bytes per weight)` operations per byte:

| Weight format | Bytes per weight | Operations per byte at 1 row | At 6 rows (1 token + 5 drafts) |
|---|---|---|---|
| FP16 | 2 | 1 | 6 |
| 4-bit | 0.5 | 4 | 24 |
| about 2-bit | about 0.26 | about 8 | about 47 |

Every decode shape is far below 139. **Decode on this card is never limited by arithmetic.** It is limited by
bytes, and below that by fixed costs. Prompt reading, with thousands of rows, is the opposite: it is
arithmetic-bound, and tensor-core kernels pay there.

**The 0.3 ms floor.** Convert the saving to milliseconds per decode round. On these builds a round was 22 to 31 ms
and the best measurement resolved about 0.05 ms per round when texts paired, about 0.12 ms otherwise. A saving
under about 0.3 ms per round (about 1 %) will not be measurable in the server. Do not spend a test window on it
unless it unblocks something larger.

Three caveats, each measured the hard way:

1. **Achievable bandwidth is below nameplate.** Measure a copy kernel on the actual card at the actual clock cap.
2. **Decoding compressed weights costs instructions per weight, not per bit.** Codebook and lattice formats spend
   several instructions per weight to unpack. One analysis in these notes counted 7.6 to 8.8 issue slots per
   weight for a 2-to-5-bit format, of which 6.0 were irreducible: going from 4 bits to 3 saved no time. The expert
   kernels of Volta sPLIt read at 290 to 415 GB/s, well under the ceiling, because they were limited by
   instruction issue. That is why an "instruction diet" won 0.87 ms per round and nineteen memory-oriented variants
   won nothing.
3. **Small kernels are latency-bound.** A kernel that reads a few hundred kilobytes never reaches the bandwidth
   ceiling; launch, ramp-up and tail dominate. Time an empty kernel in the same process and print it beside every result:
   KernelBench's read 8.3 microseconds on one host and 42.4 on another with the same card
   ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/hard/DEVLOG.md#L191-L208)).

## Step 2. Attack in this order

1. **Remove work that is sized by capacity instead of by live data.** Look for anything sized by the maximum
   context, the full store, the padded vocabulary or the maximum number of rows. The biggest single kernel win of
   the first build was adding only the live part of an index table across the cards: about 0.85 ms per round.
   The second example: scoring only the live blocks of keys cut a decode round by 13.7 % at 300K tokens.
2. **Cut launches and the gaps between them.** Fuse a small step into its neighbour. Value a fusion by the kernel
   time and gaps it removes (about 0.3 to 1 microsecond per gap inside a captured graph), not by its isolated
   benchmark. Never add chains of small library operations per layer: one attempt that added about 50 small
   operations per layer cost 6.9 ms per round. Fewer launches is not the aim in itself: what pays is that the memory
   never goes idle between two steps ([below](#one-kernel-for-a-whole-step-what-kernelbench-adds)).
3. **Then cut bytes.** Only now is a new weight kernel worth writing.

4. **Judge a copy between cards by the work beside it.** NCCL moves data with a kernel, and that kernel shares the card with
   whatever else runs. Copying 84 MB to a card in the same PCIe switch took 12.9 ms by copy engine and 14 by NCCL, hardly a
   difference; but the receiving card lost under 1 ms of its own work instead of 10 to 13. Time the neighbour, not the copy.
5. **Ask who reads the result.** The largest cut of any one step in December was work nobody read: a drafter
   computing context for every prompt row when it can reach only the last few (255 ms a chunk, now 7).

On the twelve-card build the same order held one level up: 3.78 ms of a 26.25 ms round was outside any kernel, and
the largest prompt-reading gain was not releasing memory that the next chunk asked for again.

## Step 3. What sm_70 has and does not have

| You have | You do not have |
|---|---|
| `mma.sync.aligned.m8n8k4`: FP16 inputs, FP16 or FP32 accumulate | `cp.async` (asynchronous copies into shared memory): Ampere and later |
| The WMMA 16x16x16 API on top of it | `ldmatrix` (loading tensor-core fragments from shared memory): Turing and later |
| `dp4a` and `dp2a` (8-bit by 8-bit and 8-bit by 16-bit integer dot products on ordinary cores), FP16 pairs on ordinary cores (`fma.f16x2`), `lop3`, warp shuffles | BF16, TF32, INT8, FP8 or FP4 tensor-core modes |
| Ordered loads and stores (`.relaxed`, `.acquire`, `.release`), integer atomics, one launch whose blocks wait for each other (cooperative launch) | `redux.sync` (sum across a warp), hardware barriers in memory (`mbarrier`): Ampere and later |
| 16-byte loads and stores; hints that keep a load out of the L1 cache | Pinning data in the L2 cache; loads that prefetch a set width into L2 (Turing) |
| 80 SMs; up to 96 KB of shared memory per SM (above 48 KB needs an opt-in); 64K registers per SM, at most 255 per thread | Tile copies (TMA), warp-group multiplies (`wgmma`), thread-block clusters |
| A 6 MB L2 cache: weights stream from HBM on every step | A cache big enough to hold a layer |

Sources: NVIDIA's [Volta tuning guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html) and the
[Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and
[Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) guides for what came later, and the "Target ISA
Notes" of each instruction in the [PTX reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (read 2026-12-23), which is where to check
any instruction not in this table.

Consequences:

- **Port the idea, not the code.** A kernel written for Ampere or Hopper assumes instructions this chip lacks. It
  needs a rewrite: pipelines staged through registers, fragments loaded by hand.
- **Every low-bit format is decoded in software into FP16 operands.** A 4-bit weight format does not make the
  multiply faster here. It makes the read smaller. v100-skinny's NVFP4 kernel reads at 77 % of the measured
  ceiling at one row (UPSTREAM): that is the whole gain, and it is a real one.
- **Budget the kernel.** Check the compiler's report: zero register spills; registers low enough for the blocks per
  SM you planned; hot loops under about 12 KiB of instructions; no empty blocks; grids sized for 80 SMs; read-only
  tables in global memory, not copied into each block's shared memory. Before blaming launches for a slow kernel, print
  the blocks launched and the blocks resident per SM: too few blocks looks the same from outside.
- **Pin the toolchain.** CUDA 13.0 removed offline compilation for Volta
  ([CUDA features archive](https://docs.nvidia.com/cuda/cuda-features-archive/index.html)). PyTorch keeps sm_70
  only in its CUDA 12.6 builds
  ([announcement](https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290)).
  Triton officially supports compute capability 8.0 and later, so check every Triton kernel on the card and prefer
  CUDA C++ for hot paths.

**Two traps of the chip itself**, both MEASURED on V100s in December 2026:

- **Sine and cosine have a slow road.** From position 105,615 on, rotary angles take about three and a half times as long (201 against 718
  microseconds for one layer's queries, 4,092 rows). Compute a step's angles once and let every layer read them.
- **A waiting kernel can lock a shared card.** Two processes on one card under NVIDIA's MPS service, each waiting for a flag the other
  raises: if the waiting launch fills the card (2,048 blocks of 256 threads, or 320 of 512), the flag is never raised. A limit of 97 % of
  the threads a process (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`) cured it. It does not help a launch whose blocks wait for each other.

## Step 4. State the numerics contract first

Before writing the kernel, write one sentence: *bitwise* or *tolerance*.

- **Bitwise.** If the kernel keeps the order of every sum (the same split, the same warps), the place where each value is
  rounded to FP16, and the place where each scale is multiplied in, its output must equal the old kernel's bit for bit,
  and the test is equality over every shape. The order alone is not enough: `q*scale + bias` and `(q - z)*scale` round
  differently.
- **Tolerance.** If it reorders sums (a fused epilogue, a different split, an autotuned configuration), say so, give
  the bound, and expect to pass the server's near-tie gate: greedy outputs identical, or changed only where the top
  two tokens were nearly tied.

**Never merge partial sums with floating-point atomics** in a kernel that must repeat itself. The order in which blocks
arrive changes from run to run, so the last bits do too, and a near-tied route or token flips. Give each output to one
block that adds the parts in a fixed order, or add in integers (fixed point), which any order leaves the same.

An autotuned or "suggested" configuration is a numerics change. A split count that depends on the batch size is a
numerics change that depends on the batch size: on the twelve-card build that is exactly why a prompt's last chunk
rounds differently from the others.

Know in advance that the contract can cost you the kernel. The fastest prompt-reading kernel of the first build
(-11.4 % to first token) was bit-equal on 99.4 % of elements and was not installed.

## Step 5. The switch

Every kernel goes in behind an environment switch that defaults off. With the switch off, the old code path must be
provably unchanged: a CPU test plus a comparison of the syntax tree, not only an equality test of outputs. The
replaced library is kept for rollback.

This is what makes the rest possible. A/B arms differ by one variable. A lost lever is removed by unsetting it.
Twenty pull requests could be offered upstream with no risk to anyone who did not opt in.

## Step 6. Test like an adversary

Kernels written with AI help reward weak tests. The literature the notes cite is blunt about it (a claimed
10 to 100 times speedup [walked back](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/)
after the system was found skipping the correctness check). So:

**First test the test.** A check that a wrong kernel passes is worse than none.

- **Show that the check can see the part you changed.** On KernelBench's one-step decode problem the attention moved the
  output by about 0.1 %, so a kernel with wrong attention passed. When cases were added in which attention carries the
  output, **11 of the 40 kernels that had passed failed**
  ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/mega/DEVLOG.md)). Zero the part in the *reference* first: if its output hardly moves, the case
  cannot test that part.
- **Break the kernel on purpose, several ways, and require each to fail:** all zeros, the last row dropped, one group's
  scale skipped, every expert given the same number of rows, last call's weights. In KernelBench an all-zeros kernel
  passed two of the cases for one problem, because the allowed error was larger than the answer
  ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/hard/DEVLOG.md#L105-L120)). State the tolerance as a share of the output's size.
- **When a broken kernel passes, the test is what you fix.** A build of ours that added the four cards' parts in another order
  passed 192 random cases, because ordinary numbers rarely show the order. A case in which two cards' parts cancel caught it.
- **Compute the reference in a separate process**, from the same packed weights, and save it. A kernel's library can
  change a global setting that also changes the reference.

**Then test the kernel.**

- **Shapes:** 1 to k+1 rows for a drafter that proposes k tokens; every pipeline stage; every layer role; ragged sizes;
  sizes 0, 1 and maximum; one row either side of every threshold where the kernel changes path. Every shape you time is a
  shape you check, through the same path.
- **Routing:** real histograms, then one expert with all the rows, experts with none, and counts one past each tile.
- **Errors:** the largest absolute and relative error and the ratio of the norms, element by element. Never cosine
  similarity alone: a kernel whose scales were off by a factor of two scored 1.000000
  ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/hard/results/annotations/20261017_215437_or-fable_deepseek_deepseek-v4.1-flash-1017_07_w4a16_gemm.yaml#L54-L63)).
- **Stale results:** overwrite each input *in the same buffer* and run again, with the CUDA graph active and the output
  filled with NaN first. This one test catches a cached answer, an old copy of repacked weights, and a graph that captured
  nothing.
- **Repeatability:** the same input twenty times, bit for bit. Then again with other work on the card and with random
  delays in the blocks. One KernelBench kernel cleared a counter before the barrier that made it safe: 0 failures in 110
  quiet tests, then one badly wrong step under load
  ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/mega/DEVLOG.md#L30-L36)).
- **Tools:** `compute-sanitizer` memcheck (with padding between buffers, or an overflow lands silently in the next one),
  racecheck and synccheck, on one card and on each tensor-parallel worker. Racecheck sees shared memory only
  ([NVIDIA](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)); a race between blocks through global
  memory shows up only in the repeat test.
- **Fragment order on its own:** one-hot inputs against a plain loop, before the full kernel. Two swapped registers in a
  tensor-core load are easy to write and hard to see.

When a test gains a case, run it on every kernel already adopted. KernelBench did: 17 of 97 published results had to be
withdrawn ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/hard/DEVLOG.md#L133-L150)).

## Step 7. Only the end-to-end A/B decides

Isolated benchmarks misled in both directions on these builds:

| Kernel | Isolated benchmark said | Server A/B measured |
|---|---|---|
| Double-buffered dense mat-vec | 0.03 to 0.07 ms per round | -0.42 ms |
| Expert plan fused into the quantize launch | slightly slower | -0.36 ms |
| A candidate decode kernel for the NVFP4 experts | "1.45 ms of headroom" | 0.000 ms predicted on one card under a rule fixed in advance; no server window spent |

So: mirrored arms (OFF, ON, ON, OFF), milliseconds per round, an A-against-A noise measurement, a quiet machine,
untimed warm-up after each boot. The protocol is in [testing.md](testing.md). Never drop a lever, and never adopt
one, on a microbenchmark alone.

A microbenchmark is still how you choose between versions of a kernel. Make it worth reading:

- Alternate the versions inside one warmed process, and compare medians of nine or more rounds.
- Before each timed call write a buffer larger than the L2 cache (16 MB on a V100), as the server's next expert would.
- Print the bandwidth beside the card's 879 GB/s. A figure above it is a fault in the timer or the formula.
- List the processes on the card before and after. Any other one makes the run INCONCLUSIVE.
- Build the kernel with one stage removed at a time (weight loads, decoding, activation loads) to see which one the time
  is in. This needs no profiler.

When a microbenchmark is all you can afford, write the rule for it first too. The last row above is that case: the
rule said what one-card result would justify an eight-card window, the result did not, and the work was closed
honestly instead of being "probably a small win".

**The bench can have the sign wrong.** In December 2026 one launch for a whole layer's attention took 24.6 microseconds on a card by
itself, against 21.4 for the launches it was meant to replace. In the server the same kernel made a decode round 2.7 to 3.0 %
shorter, off / on / on / off, on two kinds of text, with every answer the same. A rule that dropped it at the bench would have been wrong.

**Why: a kernel alone in a loop keeps its program and its data in the card's caches.** Replayed inside a whole layer on one card, the same kernel took 35.3
microseconds against 41 to 42 for the launches it replaces. The four dense multiplies of a layer show the program's share by itself:

| Four dense launches, six rows, one V100, timing only | us |
|---|---:|
| in a loop | 51.8 |
| with 100 MB of other data read between them | 50.2 |
| with four copies of the same programs in turn | 55.7 |
| with both | 70.7 |
| in a whole layer | 72.8 |

A layer runs about 245 KB of programs, an SM keeps 128 KB, and the experts' reads empty the cache behind it. So **time a decode kernel inside a replay of its
whole layer**, and count its program size as a cost. Walking the code once ahead of each launch brought the 20 microseconds back and cost 74.

What worked was less code. The four dense multiplies were unrolled for speed; written as loops, three of them share one program, 48 KB became 13, and
every sum kept its order. Alone in a loop the small programs are 4.4 microseconds a layer slower. In the whole layer they are 20 faster.

## What does not port from Ampere or Hopper

| Technique on newer chips | Why it does not port | What was done here instead |
|---|---|---|
| FlashAttention-2 and later, FlashInfer attention | written for Turing or Ampere and later | the fork's hand-written Volta attention kernels; our fused prologue and epilogue |
| Marlin (fast 4-bit GEMM) | written for Ampere and later; no Volta path | v100-skinny's QPN kernels: quad pairs on N, weights pre-packed into fragment order, no shared memory in the main loop |
| FP8 or FP4 tensor-core GEMM (DeepGEMM and others) | no FP8 or FP4 tensor modes | decode to FP16 in registers, multiply with `mma.sync.m8n8k4` |
| Warp-specialised pipelines (some warps only load, others only compute) as the newer libraries write them | they use `cp.async` or tile copies | the next tile is loaded into registers during the current multiply, by the warps that compute. Plain-load streamer warps are untested here ([below](#one-kernel-for-a-whole-step-what-kernelbench-adds)) |

## One kernel for a whole step: what KernelBench adds

[KernelBench-Mega](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/mega/SPEC.md) asks for one kernel that runs a whole decode step of a small
Kimi-Linear-style model: 4-bit weights, four layers of attention and experts, one token at a time. The shape is close to
ours, and the best answer (Claude Opus 5.6, 2026-12-21) runs 64 times as fast as the PyTorch baseline on that card. A
good part of that cannot carry over: it keeps about 110 MB of its data pinned in the card's 128 MB L2 cache, and a V100
has 6 MB.

**What carries over is one idea: keep the memory busy across the boundaries between steps.** Not "launch once". Evidence
both ways, all UPSTREAM:

- Replaying a CUDA graph of separate kernels hides the launch cost and keeps the gaps in memory traffic.
- One launch is no win by itself. Qwen 4 Max's first single-launch version ran at 6.5 times the baseline; giving each SM
  four blocks in place of one made it 15.9 ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/mega/DEVLOG.md#L180-L183)). On
  another decode problem GPT-6.2 Astra's 28 plain launches a token (8,915 tok/s) beat Qwen's single launch with five
  barriers a layer (5,279) ([record](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/cuda/results/annotations/20261117_133536_codex_gpt-6.2-astra_03_megaqwen_decode.yaml)).
- Dropping the barriers inside such a launch won for Claude Opus 5.6 and lost for Qwen 4 Max, whose barrier-free versions
  took 548 to 2,301 microseconds a step against 361 with barriers.

What already serves on V100s, in [the twelve-card build](../optimizations/volta-12x-amplify.md#december-2026-what-changed-for-1214):
one kernel for the four-card sum and the start of the next step; partial sums sent to the card that owns the output and
added in a fixed order; the next tile loaded during the current multiply; shared memory laid out against bank conflicts.

**Untested on Volta.** Every instruction these need exists on `sm_70`; no speed is claimed.

| Idea | Where it won | What may stop it here | The test that would settle it |
|---|---|---|---|
| **Streamer warps with plain loads:** a few warps only read weights into a ring in shared memory while the rest multiply | Claude Opus 5.5's and 5.6's kernels | 96 KB of shared memory per SM; the NVFP4 kernel already reads at 77 % of the ceiling at one row (UPSTREAM), so there is at most a quarter to win | one expert matrix at 1 and 6 rows on one card against the serving kernel, 2, 4 and 6 streamer warps. Continue only past 1.8 % |
| **A queue of weight tiles in one launch** for all the experts of a layer, the last contributor finishing each expert | the fastest full-precision expert kernel | the queue is an atomic per tile; six rows give 0 to 6 rows an expert | one captured layer's routes on one card, against today's separate launches with their gaps counted |
| **Integer dot products** (`dp2a`): 16-bit fixed-point activations by 8-bit codes, exact 32-bit sums | the fastest kernel of all, for whole-number 4-bit weights | NVFP4 codes (0, 0.5, 1, 1.5, 2, 3, 4, 6) must be doubled to whole numbers first; the tensor cores may simply be faster at six rows | instructions per weight from the compiler, then one matrix at 1 and 6 rows |
| **SMs hand results to each other by polling** buffers that hold "empty" (an impossible value) until written | the fastest kernel | one lost or early read is a wrong answer | 10,000 chained steps with random delays, then the timing |
| **Guess a layer's experts early** and start reading them while its attention still runs | the fastest kernel, with an exact check afterwards | a V100 has 6 MB of L2 to hold the guess, and one expert here is 4.9 MB on each card | on paper first: how often the guess is right, times the bytes that fit. We expect a no |

**Give it hours, and do not judge an idea by its first version.** The best kernel scored 26.7 at 35 minutes, 47.8 at 7
hours and 64.2 at 20
([its log](https://github.com/Infatoshi/kernelbench.com/blob/88f5d5b23c6d49b3b63c703442813c3c5ec6d44c/benchmarks/mega/results/annotations/20261221_140740_claude_claude-opus-5-6_02_kimi_linear_decode.yaml#L43-L55)).
GPT-6.2 Astra stopped after about 75 minutes, with a pass and no estimate of what was left, at 23.5.

Licence: the KernelBench folders used here are MIT (Copyright (c) 2026 Elliot Arledge). Ideas and figures are cited; no
code is copied.

## Where to read more

- The measured time budget of a decode round on eight cards:
  [Volta Max uPLIft, docs/research/LANE-RESEARCH.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/docs/research/LANE-RESEARCH.md)
  (see also [research/](../research/README.md)).
- The same on twelve cards: [optimizations/volta-12x-amplify.md](../optimizations/volta-12x-amplify.md#where-the-time-goes).
- The published kernels: the production patches of
  [Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017/engine/production)
  and the prompt-reading kernel source of
  [Volta Max uPLIft](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e/engine/kernels/prefill-rb4).
- The kernels these builds stand on: [v100-skinny](https://github.com/dnv2003/v100-skinny) and the SM70 kernels of
  [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6).
