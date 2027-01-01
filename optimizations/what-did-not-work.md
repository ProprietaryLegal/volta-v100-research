# What did not work

Every idea below was built, or sized far enough to be closed, and lost. They are grouped by the reason they lost,
because the reason is what transfers to another machine. Each row names the build it was tested on and links its
record.

All figures are MEASURED on the build named, under that build's conditions
([builds.md](../builds.md) gives them), unless the row says ESTIMATE.

## 1. It crossed PCIe

The cards read their own memory at hundreds of GB/s and reach anything else at a few GB/s.

| Idea | Build | Result | Record |
|---|---|---|---|
| Keep the less-used experts in host RAM and read them when routed | Volta Full NVFP4 | about 975 microseconds per host-RAM expert per layer at one row. No miss path (zero-copy mapping, copy-engine DMA, a gather on the card, an AVX2 host kernel) came within about 10 ms per round (ESTIMATE from the measured miss costs) | [README](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100/blob/86c575248f5c7f67b53405f7c64efd0c24fc4936/README.md#what-did-not-work-or-is-not-yet-good) |
| One tensor-parallel group of eight cards across two boards (probe) | Volta sPLIt | the eight-way sum across the boards took 30.8 microseconds against 5.28 inside one board; best modelled round 24.65 ms against a 22.0 ms bar. No-go before a build | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| The same idea built in full: one stage on eight cards, a per-layer exchange between the boards | eight cards, one test window during the twelve-card work | against the same eight cards as two stages of four: one request -3 %, three at once -41 %, long prompt reads -26 % | [the twelve-card page](volta-12x-amplify.md#rejected) |
| A draft model on a separate GPU over the network | Volta Max uPLIft | 42.6 ms per draft round at the median against a 4.5 ms bar; the draft head itself runs in 1.7 ms there | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/README.md#what-did-not-work-or-is-not-yet-good) |
| A layer split over more than two boards with llama.cpp | DeepSeek-V4-Flash, July 2026 | fourteen cards halve the throughput of eight (7.8 against 12.2 tok/s) | [README](https://github.com/ProprietaryLegal/deepseek-v4-flash-v100#quickstart) |
| The Engram rows cached in spare card memory | Volta sPLIt | not built: all host Engram work is about 0.12 ms per round, and a round needs all 288 rows, so a partial cache removes nothing | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| Copy engines through host memory for a prompt chunk, between two boards that share a PCIe switch | DeepSeek Megaspeed Honeypot V-12 (1214) | 40 to 52 ms against 14 with NCCL's direct way. The four cards of a board together write 6.2 GB/s into host memory on this host and read 26.5. Kept only where no safe direct way exists; there the copy takes as long as NCCL's, but the cards lose 1 ms and not 40 | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |

## 2. It was faster and changed the answers

These are the expensive ones: real speed, refused.

| Idea | Build | Speed | Why refused | Record |
|---|---|---|---|---|
| Fused prefill attention with an exact softmax | Volta sPLIt | first token -11.4 % at 32K, -10.4 % at 128K | 1 of 8 greedy prompts identical; a confident token moved. 99.4 % of attention elements were bit-equal: the order of the score sums differed | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| Expert top-p pruning | Volta sPLIt | none: 78 tok/s against 99 | greedy output changed; the method drops experts the model would use | same |
| Tensor-core decode attention with a split sum | Volta sPLIt | -0.143 ms per round, not detectable | a confident token moved in 6 of 8 rows | same |
| An FP16-packed shared-expert kernel | Volta sPLIt | 25.30 to 25.15 ms per round | KL divergence up to 0.17 | same |
| Prompt chunks of 4,096 or 16,384 tokens in place of 8,192 | Volta sPLIt | 4,096 saved 5.6 % of first-token time at 32K; 16,384 was slower | the chunk size changes how a long prompt rounds; a confident token moved | same |
| The suggested tuning configuration of the dense kernel | Volta sPLIt | no gain | 2 of 8 identical. An autotuned configuration is a change of rounding | same |
| Three prompt chunks in flight for one request | DeepSeek Megaspeed Honeypot V-8 (1214) | not reported | none of the seven reference answers stayed the same | [what-worked.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md#left-out) |
| Fast prompt reading from compressed records | Volta Max uPLIft | first read near 200K tokens 86 to 119 s against 155 to 165 s | **adopted as the default anyway**, with the label "quality not established": it changes output from the first token and no closeness test has run on it | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/README.md#first-release-2026-11-10-and-2026-11-11-commits-b6f94ad-and-528f59d-what-it-held) |

The last row is not a refusal. It is listed here so that a reader sees the one place where speed was taken without a
quality verdict, and that the page says so.

## 3. The round got shorter and the tokens got fewer

Speculative decoding makes tokens per second the product of two things. Several ideas improved one and lost more on
the other.

| Idea | Build | Result | Record |
|---|---|---|---|
| Verify at most 3 drafts per round | Volta sPLIt | round -2.09 ms, accepted drafts -0.877 per round: -14.5 % tok/s | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| Probabilistic sharded drafts for thinking mode | Volta sPLIt | +0.05 to +0.15 accepted drafts, +0.5 to +1.55 ms per round: -3.1 to +0.6 % tok/s | same |
| Draft temperature 1.2 or 0.85 | Volta sPLIt | -2.9 % tok/s, or about 0 | same |
| 3 or 4 drafts per round | Volta sPLIt | refused at boot: the drafter checkpoint's block size is 5 | same |
| A coarse output head ranks the drafter's words, the exact one scores only the leaders (`GUESS6`) | DeepSeek Megaspeed Honeypot V-12 (1214) | 1.7 % more rounds; writing got slower | [kernel guide](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/LLM-README.md#v41draft5) |

## 4. The kernel was not limited by what the idea fixed

| Idea | Build | Result | What the kernel was limited by | Record |
|---|---|---|---|---|
| Activation prefetch and evict-first weight hints | Volta sPLIt | -0.04 ms: neutral | the expert kernels run at 24 % occupancy and stall on long scoreboard waits, not on memory | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| Warming the L2 cache with the next weight matrix on a side branch | Volta sPLIt | lost | the warm-up stretched to 21 to 28 microseconds beside the main kernel | same |
| A deeper prefetch in the dense kernel | Volta sPLIt | 1.2 to 5 microseconds slower in every variant | the existing double buffer is enough | same |
| 19 variants of the expert kernel | Volta sPLIt | none beat production; half-warp variants 25 to 30 % slower | instruction issue and latency. This led to the instruction diet, which won 0.87 ms | same |
| A lookup-free repack of the IQ1_M expert format | Volta sPLIt | 360 to 344 instructions per 256 weights (-4.4 % against a 20 % bar), +35.7 % bytes | not worth the memory. No-go before a build | same |
| 64 rows per weight load in the prompt-reading expert kernel | Volta Max uPLIft | the same bits, slower: 204 registers per thread, up to 1.39 times the old time per cycle | registers and shared memory on this chip | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/README.md#what-did-not-work-or-is-not-yet-good) |
| A tensor-core prompt-reading kernel that is not bit-equal | Volta Max uPLIft | 21.8 % slower on one card than the kernel it would replace | - | same |
| A new decode kernel for the NVFP4 experts | Volta Max uPLIft | closed without a build on eight cards: on one card the variants predicted 0.000 ms per round by a rule fixed before the data | the "1.45 ms" that started the work was an upper bound on headroom, not a prediction | same |
| A lookup table for decoding EXL3's trellis | DeepSeek Megaspeed Honeypot V-8 (1214) | 1,722 microseconds a layer against 240 for integer arithmetic | not analysed; the table competes for a small cache | [what-worked.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md#left-out) |
| 200 W in place of 150 W per card | Volta sPLIt | -0.06 ms per round: neutral | decode is not power-bound | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| Asking for the next dense weights ahead: prefetch to L2, plain loads, a second stream | DeepSeek Megaspeed Honeypot V-12 (1214) | at best 1.2 microseconds less in one of eight cases, equal or slower in the rest | the kernels already run within about 20 % of a pure read | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| Placing the matrices of a layer close together, against page-table misses | DeepSeek Megaspeed Honeypot V-12 (1214) | within 0.4 microseconds | not address translation | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| The router's scores and choice of experts in small programs too (20.8 to 5.7 KB) | DeepSeek Megaspeed Honeypot V-12 (1214) | same bytes; a whole layer 333.1 and 334.1 microseconds without, 336.6 and 336.7 with | less code is not a gain by itself: the small router is 4 microseconds slower than the unrolled one, and with the other programs already small the layer no longer gave them back | [how small programs helped elsewhere](../method/kernel-building.md#step-7-only-the-end-to-end-ab-decides) |
| Walking each dense program's code once before its launch, against a cold instruction cache | DeepSeek Megaspeed Honeypot V-12 (1214) | gives 19.6 microseconds a layer back, costs 74 | the cold code is real, the walk costs more. A first probe had cleared the code because it read only 8 MB between launches; with the 100 MB a layer reads, the 20 microseconds appeared | [how it was found](../method/kernel-building.md#step-7-only-the-end-to-end-ab-decides) |
| One launch for the mix after both halves of a layer, its balancing left to the next launch | DeepSeek Megaspeed Honeypot V-12 (1214) | the same bits; 19.0 microseconds against 15.5 for the form that serves the expert half only | not analysed | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| Router and shared expert of a six-row layer in one launch | DeepSeek Megaspeed Honeypot V-12 (1214) | 26.7 to 28.8 microseconds against 24.4 for the four launches, and the last bit of 16 weights differed | not analysed | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| The shared expert started before the router, on a second stream | DeepSeek Megaspeed Honeypot V-12 (1214) | the same answers; a writing round 0.6 to 2.0 % longer in four of four pairs | our reading: what runs beside the router holds the router up, and everything waits for the router | the build's working record |
| The router's scores shared over four cards, its picks and the experts' plan in one launch | DeepSeek Megaspeed Honeypot V-12 (1214) | the same bits in 48 of 48 cases; 38.9 microseconds a layer against 36.6 warm, 595 against 591 with the cache cold | not analysed | the build's working record |

## 5. It was a scheduling or host change that cost more than it saved

| Idea | Build | Result | Record |
|---|---|---|---|
| Asynchronous scheduling with a pipeline and speculative decoding | Volta sPLIt | +1.678 ms per round slower once its crash was fixed. 1Cat's own [issue #852](https://github.com/1CatAI/1CatRT/issues/852) (zambalee) reports +55 % decode from turning it off on a two-stage V100 build (UPSTREAM) | [levers](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work) |
| CPU pinning, a spin-wait in the broadcast queue, 8 router warps | Volta sPLIt | +0.079 ms; +0.04 to +0.09 ms; -0.027 ms (neutral) | same |
| A fused layer transition, three variants | Volta sPLIt | slower or neutral | same |
| Releasing the allocator's cache more often (at 512 rows) | DeepSeek Megaspeed Honeypot V-12 | the same memory peak; larger turns' first token 10.9 s against 5.2 s | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md#what-did-not-work-or-is-not-yet-good) |
| Gathering four hand-off fields in one message | DeepSeek Megaspeed Honeypot V-12 (1214) | +1.08 %, under the 1.8 % line; stays off | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| Three layers of each prompt block moved to the idler second board | DeepSeek Megaspeed Honeypot V-8 (1214) | exact, but one pair 1.2 s faster and one 1.5 s slower, for 3.8 GiB more per card | [what-worked.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md#left-out) |
| Awaiting each hand-off between stages | DeepSeek Megaspeed Honeypot V-12 | no memory gain (31,664 against 31,628 MiB) | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md#what-did-not-work-or-is-not-yet-good) |
| Tuning the host's BIOS for speed and for faster transfers (a fenced test, 2026-11-13) | Volta Max uPLIft, eight-card host | stage A: no difference. Stage B, a memory remap meant to give one NUMA node: it did not. Every setting went back to Auto. Side finding, still open: the first model boot after a host reboot reads prompts slowly, the second is normal | the build's working record |
| Prompt chunk size chosen by prompt length | Volta Max uPLIft | the same output on only 25 of 31 cases and 522 MiB more card memory | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/README.md#what-did-not-work-or-is-not-yet-good) |
| Prompt slots as a way to serve a short request during a long read | Volta Max uPLIft | the short request starts in 4.1 to 4.3 s and not 56.8 s, but decodes at 15.3 tok/s until the read ends, and both requests end later than with one slot | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/README.md#speed) |
| More requests at once than pipeline stages | DeepSeek Megaspeed Honeypot V-12 | four together gave 6 % more than three (306.6 against 288.0 tok/s, summed) | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md#first-release-2026-11-18-commit-2e291f3-what-it-held) |
| Two server processes on one card without NVIDIA's MPS service | DeepSeek Megaspeed Honeypot V-12 (1214) | a process that only waits for another card took half of its neighbour's time (132 against 271 to 281 ms). Under MPS nothing was visible | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| Cutting a short follow-up in two chunks so that two boards overlap | DeepSeek Megaspeed Honeypot V-12 (1214) | against the uncut turn the first difference came at token 4 (median of 12 answers; 104 asked), the uncut turn repeated was identical 12 of 12 | pieces of another size round differently and the model makes that grow over a long prompt; a comparison of the saved states found nothing lost where the pieces meet | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| A processor core of its own for each worker | DeepSeek Megaspeed Honeypot V-12 (1214) | -0.7 % a round, inside the 1.8 % band | not shown to help | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |
| Starting the next writing round early on guessed tokens | DeepSeek Megaspeed Honeypot V-12 (1214) | closed before building: it pays only when all five guesses are kept, 9 to 12 % of rounds on reasoning text | [kit README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/kit/PP3KIT23-over-cut/README.md) |

## 6. It did not survive first contact with the hardware

| What | Build | What happened | Record |
|---|---|---|---|
| The four-card package of the later patches | Volta sPLIt | failed to boot in its smoke test; marked not current | [four-card.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/four-card.md) |
| The first three-stage boot | DeepSeek Megaspeed Honeypot V-12 | 15 of 15 answers wrong: the scheduler did not space decode steps by the pipeline depth | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md#what-did-not-work-or-is-not-yet-good); [the build's page](volta-12x-amplify.md#what-had-to-be-built) |
| Two engine changes that had passed CPU tests | DeepSeek Megaspeed Honeypot V-12 | one died on a table sized for four slots, one refused to boot in the model loader. Their CPU tests had not gone through the server's real entry point | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md#what-did-not-work-or-is-not-yet-good) |
| The first fast-reading variant | Volta Max uPLIft | stopped the host or a card on one long chat, three times of three, until the host's power delivery was changed | [README](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/README.md#what-did-not-work-or-is-not-yet-good) |
| A quantized key cache with llama.cpp | DeepSeek-V4-Flash | healthy status, confident nonsense, no error | [README](https://github.com/ProprietaryLegal/deepseek-v4-flash-v100#the-july-bug-affected-both-cpu-and-cuda) |

## What the losses have in common

1. **An isolated kernel benchmark was wrong in both directions.** It predicted 0.03 ms for a change that gave 0.42,
   and it showed gains for changes that lost in the server. No lever was adopted or dropped on a microbenchmark.
2. **"Not detectable" is not "no effect".** With a run-to-run spread of about 0.12 ms, a true 0.15 ms gain passes
   a 0.15 ms rule about 40 % of the time
   ([method](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/method.md#detection-power-and-drift)).
   Several rows above are honest unknowns, not proofs of zero.
3. **The largest gains were not kernels.** Keeping a request in the batch (-24.8 % at 128K), a transport setting
   (-14 % first token), a prompt cache that survives a changed reply (0.69 s against 31 s), not releasing memory
   that is asked for again (+10 to 13 % reading). Each was found by timing where the request waited.
