# A 2026 model on 2018 GPUs: everything we learned running DeepSeek-V4.1-Flash on Tesla V100s

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

*Published 2026-11-18, brought up to date 2026-12-30. Every number is labelled MEASURED (on our hardware, with its
conditions), UPSTREAM (someone else's, linked) or ESTIMATE (arithmetic), and links to its source. The failures are told
as plainly as the wins.*

[Notes from the V100 builds](posts/index.md) — the choices we made, what worked and what each choice cost.

## What works today

**Version 5.2 of our engine, January 1, 2027.** Qwen4 now also runs on one card with 32 GB. DeepSeek runs on twelve cards and, with the routed experts in host memory, on eight. On four cards it runs too, and we are still making it faster. On twelve cards it reads pictures if you ask for it. The DeepSeek measurements on our engine are from January 1, those of Muse from December 30, those of Qwen4 from December 31 on four cards and from January 1 on one.

| Cards | Build | What it serves | Writing, one request | Reading a long prompt | Can you start it from the public files? |
|---|---|---|---|---|---|
| **12** (three boards) | [DeepSeek Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) (measured 2027-01-01), on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it) | DeepSeek-V4.1-Flash-1214, every expert in the original 4-bit form on the cards | after 128K: 373 tok/s code, 222 prose | 128K: 16,474 tok/s, first token after 8.0 s (eight at 185 W, four at 200 W) | **Yes, it installs itself.** `git clone` and one script: engine, 510 GB of DeepSeek's own weights, packing, start. Check the [twelve-card requirements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it) before downloading the weights |
| **8** (two boards) | [DeepSeek Megaspeed Honeypot V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4) (2027-01-01), on [our own engine, version 5.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/tree/v5.1) | DeepSeek-V4.1-Flash-1214, every expert in the original 4-bit form: all of them in host memory, 12,512 of 15,360 on the cards as well | after 8K: 360 tok/s code, 213 prose; after 128K: 327 code, 202 prose | 128K: 8,854 tok/s, first token after 14.8 s | **Yes, it installs itself.** `git clone` and one script: engine, 510 GB of DeepSeek's own weights, packing, start. It needs 501 GB of memory and 1.1 TB of disk. With the n-gram tables read from an NVMe 305 GB of memory are enough; it then reads and writes more slowly |
| **1, 2 or 4** | [Muse Glimmer Megaspeed Honeypot V-1 to V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB) on our own engine (2026-12-30) | Muse Glimmer 1.5 30B, text and pictures, in [our own NVFP4 weights](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4) with Meta's drafter | after 1K, temperature 0: one card 123 tok/s code and 96 prose, two 238 and 184, four 399 and 310 (185 W a card) | 30K: one card 1,273 tok/s, two 2,349, four 4,612 | **Yes, it installs itself.** `git clone` and one script: engine, 19 GB of weights, start. Add `PICTURES=1` for pictures. It needs CUDA 12.8, g++ 13, Rust, 24 GB of free memory and 45 GB of disk (60 with pictures) |
| **1, 2 or 4** | [Its earlier package](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/tree/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84#the-package-on-1catrt) on 1CatRT (2026-12-28) | Muse Glimmer 1.5 30B, text and pictures, in Meta's own NVFP4 weights | after 1K, temperature 1, the mean of prose, law, code and reasoning: one card 106 tok/s, two 196, four 329 | 30K: one card 1,292 tok/s, two 2,480, four 4,602 | **Yes, it installs itself.** `git clone` and one script: engine, 19 GB of weights, start. It needs CUDA 12.8, Rust and 24 GB of memory |
| **4**, 16 GB used of each, all linked by NVLink (measured on 32 GB cards held to 16 GB) | [Qwen4 Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB) on our own engine (2026-12-31) | Qwen4-35B-A3B in NVFP4, text and pictures, in RadixArk's weights or [ours](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4), with Inco AI's drafter | after 1K, temperature 0: 663 tok/s code, 539 prose (185 W a card) | 120K: 19,389 tok/s, first token after 6.2 s | **Yes, it installs itself.** `git clone` and one script: engine, 49 GB of weights, start. Add `PICTURES=1` for pictures. It needs CUDA 12.8, g++ 13, Rust, 28 GB of free memory and 115 GB of disk |
| **1**, 32 GB | The same model on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4-run.md), version 5.2 (2027-01-01) | Qwen4-35B-A3B in NVFP4, text only, in RadixArk's weights with Inco AI's drafter. The attention, the shared experts and the small mixing layers, which these weights leave in 16 bits, are kept in 12 | after 1K, temperature 0: 288 tok/s code, 230 prose (200 W) | 120K: 6,536 tok/s, first token after 18.3 s | **Yes, it installs itself.** `git clone` and one script: engine, 49 GB of weights, start. It needs CUDA 12.8, g++ 13, Rust, 28 GB of free memory and 100 GB of disk |
| **4**, 16 GB each, with or without NVLink (measured on 32 GB cards held to 16 GB; a user has run it on four real 16 GB cards) | [Its earlier package](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/e1aad468457c874093b96be59999d79ac790dcc8#the-package-on-1catrt) on 1CatRT (2026-12-27) | Qwen4-35B-A3B in NVFP4: with NVLink text and pictures; without it text only, or pictures too at a slower reading speed | after 1K: with NVLink 541 tok/s code, 428 prose; without it 251 code, 186 prose | with NVLink 115K: 16,660 tok/s, first token after 6.9 s; without it 149K: 9,746 tok/s, 15.3 s | **Yes, it installs itself.** `git clone` and one script: engine, 47 GB of weights, start. It needs CUDA 12.8, Rust and 44 GB of memory, 31 without NVLink |
| **4** (one board) | [Mistral 5 Nano Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4) (2026-12-27) | NemoChonk-Nano 95B, text and pictures, in Mistral's own MXFP4 weights | after 1K: 324 tok/s code, 295 prose; after about 120K: 319 code, 294 prose | 116K: 14,478 tok/s, first token after 8.0 s | **Yes, it installs itself.** `git clone` and one script: kernels, engine, 63 GB of weights, start. It needs CUDA 12.8 and Rust |
| **8** (two boards) | [DeepSeek Megaspeed Honeypot V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4) (2026-12-26) | DeepSeek-V4.1-Flash-1214, 7,449 of 15,360 experts in the original 4-bit form, the others in EXL3 at 2.4 bits | after 128K: 319 tok/s code, 183 prose; the mean of four kinds of text is 245 (239 after 1K) | 128K: 11,457 tok/s, first token after 11.2 s (lengths rounded) | One script installs it with the [model files on Hugging Face](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4). |
| **4** (one board) | [DeepSeek Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4) (2026-12-26) | DeepSeek-V4.1-Flash-1214, every expert in the original 4-bit form: all of them in host memory (260 GiB), two fifths on the cards as well | short prompts: 133 tok/s code, 114 prose; after 128K: 108 code, 107 prose | 128K: 6,804 tok/s, first token after 19.3 s | **Yes, it installs itself.** `git clone` and one script: compiler, engine, the [converted model](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4) (421 GB), start. It needs 308 GiB of memory and about 455 GB on an SSD |
| **12** (three boards) | [Inkling Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) (2026-12-26) | Inkling 2 Small, text only, NVFP4 experts and 8- and 9-bit dense matrices | 277 tok/s legal text and 383 code, two questions each at temperature zero in chats starting at 127,642 tokens | 128,000 tokens cold in 11.56 s, then a follow-up of 877 new tokens in 0.279 s, three trials each | **Yes, it installs itself.** `git clone` and one script: kernels, server, the [model files on Hugging Face](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4), start. It needs CUDA 12.4, GCC 13, Python 3.12, 130 GiB of memory and about 400 GB of disk |
| **4** (one board) | [Swift 1.5 on four V100s](https://github.com/ProprietaryLegal/swift-1.5-v100) | Swift 1.5, a 27B model | 247.7 tok/s after a 12K-token prompt, 203.5 after 96K | 96K tokens: first token after 41.6 s | **Yes.** The installer fetches the stock 1Cat-vLLM 1.5.1 wheel and the weights. It needs 50 GB of free disk space |

Earlier builds, superseded in December 2026 and kept as a record; their repositories alone do not make a running server:
[Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017), [Volta Max uPLIft](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e) and [Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100). The [build records](builds.md) explain what each served.

Each row has its own model, date, text and power settings ([builds.md](builds.md)), so the rows are not a ranking.
*tok/s* is tokens per second; a token is about three quarters of a word. *Experts* are the parts of the model that take
most of its memory. Which one to clone, and four things to know before you start:
[the repository's front page](https://github.com/ProprietaryLegal/volta-v100-research#which-one-to-clone).

This page is the long read. It explains the V100's architecture and how it compares with newer chips, how the 1Cat-vLLM
community made it serve current models, every speed optimization we made in six builds of DeepSeek-V4.1-Flash on four,
eight and twelve V100s (with the ones that lost), how each was tested, when each is likely to apply to another machine, how to
write a kernel for this chip, and what the hardware costs, gives and takes.

## Contents

| Section | What is in it |
|---|---|
| [What you can use from this page](#what-you-can-use-from-this-page) | the six points to take away |
| [Part 1: Volta's architecture](#part-1-voltas-architecture) | FP16-only tensor cores, fast HBM2, NVLink inside a board, PCIe between boards |
| [Part 2: How it compares with newer chips](#part-2-how-it-compares-with-newer-chips) | what each generation added, and what a 4-bit format buys on a card with no 4-bit hardware |
| [Part 3: How it was made to work under 1Cat-vLLM](#part-3-how-it-was-made-to-work-under-1cat-vllm) | who built what; pipeline stages of tensor-parallel cards |
| [Part 4: Every optimization, build by build](#part-4-every-optimization-build-by-build) | one table per build: what it gave, what it cost, whether it changes answers; the losers too |
| [Part 5: The whole process of testing](#part-5-the-whole-process-of-testing) | rules before data, fenced windows, two judges, what went wrong |
| [Part 6: When an optimization is likely to apply](#part-6-when-an-optimization-is-likely-to-apply) | a decision table keyed on your cards, your context and your requests |
| [Part 7: How to build a custom kernel for sm_70](#part-7-how-to-build-a-custom-kernel-for-sm_70) | sizing, the order of attack, the numerics contract, what does not port |
| [Part 8: The hardware, what it costs and what it gives](#part-8-the-hardware-what-it-costs-and-what-it-gives) | prices, power, drawbacks in the founder's own words; [the hardware list](hardware.md) |
| [Part 9: The builder skill](#part-9-the-builder-skill) | the method packaged for coding agents |
| [Part 10: Every final build and every source](#part-10-every-final-build-and-every-source) | links |

## What you can use from this page

A Tesla V100 is a datacenter GPU from 2017. Four of them on an NVLink board hold 128 GB of fast memory and cost
about $2,400 used when we bought ours ([part 8](#part-8-the-hardware-what-it-costs-and-what-it-gives)). This page
is what we learned from running DeepSeek-V4.1-Flash, a 40-layer mixture-of-experts model, on four, eight and twelve of
them since October 2026, after months of serving smaller models on the same hardware:

- **It works, and it is fast enough to use.** On twelve cards, MEASURED 2027-01-01 (medians): after a 128K-token
  prompt, 373 tok/s writing code and 222 writing prose, the prompt read in 8.0 seconds
  ([DeepSeek Megaspeed Honeypot V-12](builds.md#volta-12x-amplify)). On eight cards with every expert on the cards, MEASURED 2026-12-26: after a prompt of 128,000
  tokens, 319 tok/s writing code and 212 writing law, the prompt read in 11.2 seconds
  ([DeepSeek Megaspeed Honeypot V-8](builds.md#volta-8x-amplify)). On eight cards with every expert in the original 4-bit form and in host memory, MEASURED 2027-01-01:
  after 8K, 360 tok/s writing code and 213 writing prose; a prompt of 128K tokens read in 14.8 seconds
  ([DeepSeek Megaspeed Honeypot V-8 FP](builds.md#v-8-fp)). On four cards with every expert in host memory, MEASURED 2026-12-26:
  short prompts, 133 tok/s writing code and 114 writing prose; a prompt of 128K tokens read in 19.3 seconds
  ([DeepSeek Megaspeed Honeypot V-4](builds.md#volta-4x-amplify)).
- **Much of that speed is other people's work**, chiefly the [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6) fork
  and the [v100-skinny](https://github.com/dnv2003/v100-skinny) kernels. [Part 3](#part-3-how-it-was-made-to-work-under-1cat-vllm)
  says who did what. The twelve-card build now runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine); [its credits](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/CREDITS.md)
  name what it took from others.
- **The card is never short of arithmetic when it writes. It is short of memory bandwidth and it loses time
  between kernels.** Every optimization that won follows from that ([part 1](#part-1-voltas-architecture)).
- **The largest gains were not kernels.** A cache that survives a changed reply (0.69 s in place of 31 s), one
  transport setting (-14 % to the first token), not re-sending a request's history every step (-25 % of a round
  at 128K).
- **More than forty ideas lost**, some of them faster than what we kept. They are all listed with their numbers
  ([what did not work](optimizations/what-did-not-work.md)).
- **The method is the reusable part**: a rule written before its data, a reference measured in the same hour, and
  a judge that cannot be talked into a pass ([part 5](#part-5-the-whole-process-of-testing)).

If you only want to know whether
an idea applies to your machine, go to the [decision table](method/decision-table.md).

![The build family tree: other people's work, PLI Labs' earlier builds, and the four Volta builds of November 2026](assets/family-tree.svg)

*The family tree as of November 2026. DeepSeek Megaspeed Honeypot V-8 and V-4 (December) are not drawn: they run on the engine of the twelve-card package on 1Cat-vLLM. Our own engine, on which the twelve-card build runs since December 29, is not drawn either.*

## Part 1: Volta's architecture

The V100-SXM2-32GB is NVIDIA's Volta generation, compute capability 7.0, called `sm_70` by the compiler. Four
facts about it decide everything below.

![One Tesla V100 card: 80 SMs, FP16-only tensor cores, a 6 MB cache, 32 GB of HBM2, NVLink inside its board, PCIe outside](assets/volta-card.svg)

**1. Its tensor cores do one thing.** Volta introduced tensor cores, and its only tensor instruction is
`mma.sync.m8n8k4`: half-precision (FP16) inputs, FP16 or FP32 accumulation. There is no FP8, FP4, BF16 or INT8
tensor path. Two helper instructions that every later fast kernel leans on are missing too: `ldmatrix` (Turing) and
`cp.async` (Ampere). Source: NVIDIA's [Volta tuning guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html)
and the later guides for what was added. A kernel written for a newer chip does not port. Its idea might.

**2. Its memory is fast, and that is the number that matters.** 32 GB of HBM2 at 900 GB/s on the data sheet;
879 GB/s read, measured (UPSTREAM, [v100-skinny](https://github.com/dnv2003/v100-skinny)). The FP16 tensor cores
give about 125 TFLOPS at the full 1,530 MHz clock
([Volta whitepaper](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)).
Divide one by the other: the card must do about 139 floating-point operations per byte it reads to keep its
tensor cores busy.

**3. Writing a token does almost no arithmetic per byte.** To write one token the model multiplies each weight
matrix by one row, or by six rows when a drafter proposes five tokens ahead. That is about 1 operation per byte
for FP16 weights and at most about 47 for 2-bit weights at six rows
([arithmetic](method/kernel-building.md#step-1-size-it-before-you-build-it)). All of it is far below 139. So in
decode the tensor cores wait. Time is bytes read divided by bandwidth, plus fixed costs: about 2,089 kernel
launches per round on the eight-card build, and the gaps between them (MEASURED by profile, 2026-11-03,
[research note](research/kernels/KERNEL-RESEARCH-CLAUDE-NOTES.md)). Reading a prompt is the opposite case:
thousands of rows at once, plenty of arithmetic per byte, and tensor-core kernels pay.

**4. The cards are joined by two very different wires.** Four cards share an SXM2 board with an NVLink 2.0 mesh.
Boards reach each other, and the host, only through PCIe Gen3. MEASURED on our machines: adding four cards'
partial results takes 5.28 microseconds inside a board and 30.8 across two boards
([source](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md#did-not-work));
a card reads weights from host memory at 3.5 to 4.9 GB/s
([source](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100/blob/86c575248f5c7f67b53405f7c64efd0c24fc4936/README.md#what-did-not-work-or-is-not-yet-good)),
about two hundred times slower than it reads its own.

The rule that follows: **tensor parallelism inside a board, pipeline parallelism across boards, and nothing a
round needs on the far side of PCIe.**

## Part 2: How it compares with newer chips

Each generation since added an instruction the previous one lacked. The table shows what was added and what it
means for a model stored in few bits.

| Generation | Tensor-core arithmetic | Data movement inside a kernel | Low-bit weights |
|---|---|---|---|
| **Volta** V100 (`sm_70`, 2017) | `mma.sync.m8n8k4`, FP16 only | by hand: global memory to registers to shared memory | none in hardware. Every format is unpacked in software into FP16 operands |
| Turing (`sm_75`) | larger FP16 tiles; INT8 and INT4 modes; `ldmatrix` | by hand | INT8, INT4 |
| Ampere A100, RTX 30 (`sm_80`, `sm_86`) | BF16, TF32, INT8; sparse modes | **`cp.async`**: asynchronous copies into shared memory | INT8; no FP8 or FP4 |
| Hopper H100 (`sm_90`) | warp-group multiplies (`wgmma`) fed from shared memory | **TMA** tile copies; thread-block clusters | **FP8** in the tensor cores |
| Blackwell B200 (`sm_100`) | `tcgen05` with its own accumulator memory | TMA | **FP8, FP6, FP4**, with block scaling (MXFP4, NVFP4) |
| DGX Spark GB10 (`sm_121`) | warp-level `mma.sync` with block-scaled FP4 and FP8; no `tcgen05` | - | FP4 and FP8 in hardware, on 128 GB of unified memory at **273 GB/s** |

Sources: NVIDIA's [Volta](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html),
[Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html),
[Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and
[Blackwell](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) tuning guides and the
[DGX Spark hardware overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html); the full table with its
references is in [our kernel survey](research/kernels/KERNEL-RESEARCH-REPORT.md).

**What a 4-bit format buys on a card with no 4-bit tensor cores.** On Blackwell, NVFP4 weights go into the
tensor cores as they are. On Volta they cannot. A kernel reads the 4-bit codes, unpacks them in registers into
FP16, and multiplies with the one tensor instruction it has. The multiply is no faster. **The read is four times
smaller**, and decode is limited by the read. v100-skinny's NVFP4 kernel reaches 77 % of the measured read
ceiling at one row (UPSTREAM). So "NVFP4 cannot help on a V100" is wrong, and so is "fewer bits are always
faster": unpacking costs instructions per weight, not per bit. Our 2-bit expert kernels read at only 290 to 415
GB/s because they were limited by instructions issued, not by memory (MEASURED,
[Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017#speed)).

**The comparison that surprised us.** One V100 has 3.3 times the memory bandwidth of a whole DGX Spark (900
against 273 GB/s, both published). The Spark has the modern instructions; the old card has the wider road. For a
task limited by bytes per second, eight-year-old HBM2 is not obsolete.

## Part 3: How it was made to work under 1Cat-vLLM

Upstream vLLM dropped Volta. [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6), by 1CatAI, is the fork that kept
it (since its version 2 the project is called 1CatRT and is a new engine in Rust; the fork is its releases up to v1.6.1): Volta kernels for quantized layers, a Volta attention backend, CUDA graphs on `sm_70`, speculative decoding,
pipeline parallelism. The optimizations on this page were made on it; since December 29, 2026 the twelve-card build itself runs on
[our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine). The pieces, and whose they are:

| Piece | What it does | Whose |
|---|---|---|
| The DeepSeek-V4.1 package for one four-card board | The model on `sm_70`: its kernels, 512K of packed key-value storage, the launcher. A warm decode round of 24.9 ms (UPSTREAM) | yangzhuxinyzx, [#1277](https://github.com/1CatAI/1CatRT/pull/1277) |
| The QPN kernels for NVFP4 and FP8 | 4-bit and 8-bit weights unpacked into FP16 tensor-core operands, with no shared memory in the main loop | Dennis Vertzyas, [v100-skinny](https://github.com/dnv2003/v100-skinny); packaged into 1Cat by Peuqui, [#742](https://github.com/1CatAI/1CatRT/pull/742) |
| The speculative drafter (DSpark) | A small model proposes five tokens; the big model checks all five in one pass and keeps the ones it agrees with | DeepSeek's design; the 1Cat verifier by yangzhuxinyzx, [#274](https://github.com/1CatAI/1CatRT/pull/274) |
| The EXL3 engine for this model | EXL3 experts, attention inside CUDA graphs, the drafter, a 1M-token context. Our first eight-card build ran on it | rivetphilbot, [#1243](https://github.com/1CatAI/1CatRT/pull/1243); published by Phil Tompkins as [deepseek-v4.1-v100](https://github.com/philbert440/deepseek-v4.1-v100) |
| Synchronous scheduling | Turning asynchronous scheduling off gave +55 % decode on a two-stage V100 build (UPSTREAM) | zambalee, [issue #852](https://github.com/1CatAI/1CatRT/issues/852) |
| The first run of the official checkpoint on twelve and on eight V100s | Three stages of four, or two; the legal stage cuts. About 3 tok/s (UPSTREAM) | PLI Labs, [#1031](https://github.com/1CatAI/1CatRT/pull/1031) |
| The port of #1277 to two boards, and then to three | Below | PLI Labs |

**The layout.** The model has 40 layers. A board holds four cards in tensor parallel: each card has a quarter of
every matrix and the four add their partial results after every layer, over NVLink. That is one **stage**. The
layers are cut into two stages on eight cards, or three on twelve, and only the hand-off from one stage to the
next crosses PCIe.

![The model's layers cut into pipeline stages, each stage one four-card NVLink board](assets/pipeline-stages.svg)

Not every cut is legal. The model's sparse attention reads from a few "source" layers, and a stage must begin at
one. With the memory of a card as the second constraint, that leaves layer 20 for two stages and layers 14 and 28
for three.

**What the port was.** #1277 serves this model on one board by keeping a third of the experts in host memory. On
fresh text it then ran at 25 tok/s against 97 warm, because of the fetches (MEASURED on one of our boards,
[source](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/four-card.md)).
Putting the second half of the model on a second board means no expert is ever fetched. That is Volta sPLIt:
99 tok/s on the day of the port, before any optimization.

**Long context** comes from the model and the package: packed key-value storage with a ring of recent positions on
the cards and the rest in host memory; prompts read in chunks of 8,192 tokens; a prefix cache. We measured needle
retrieval at 450K and 498K tokens: 6 of 6 in 4 of 4 runs.

Every credit, with each pull request's author and state checked on 2026-11-18, is in [CREDITS.md](CREDITS.md).

## Part 4: Every optimization, build by build

The December builds first, then the November builds they grew from. One short table per build here; the full tables, with every loser, are linked from each heading. "Answers" says
whether the change can alter the model's output: *bitwise* (same bits), *near-tie* (may differ only where two
tokens were almost tied; gated), *rounding* (a different but equally valid rounding, judged by closeness) or
*changes* (it does, and the row says what was done about it).

### DeepSeek Megaspeed Honeypot V-12 (twelve cards, every expert native, all on the cards) · [full table](optimizations/volta-12x-amplify.md)

These are the optimizations of the package on 1Cat-vLLM. Since 2026-12-29 the build runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine). The [launcher](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/scripts/deepseek.sh) makes a twelve-card text pack. The figures of January 1, 2027 are in [builds.md](builds.md#volta-12x-amplify).

Serves DeepSeek-V4.1-Flash-1214 since 2026-12-17. The December work was kernels for the exact shape of a writing step (six
rows: one token and five drafts), and row work in prompt reading split across the four cards of a board instead of being
done four times. Between the benches of 2026-12-17 and 2026-12-20 one request wrote 5.9 to 8.2 % faster and read long
prompts 8.8 to 11.8 % faster; power and memory clock changed too, and the run does not separate the causes. A second round of
work on 2026-12-23 went over every kernel and every hand-off again: in a test with the same cards, power and clocks the wait for
a follow-up's first word in a long chat changed by -31.3 % (1,024 new tokens) and -29.2 % (4,096), and the energy
of the same requests by -23.7 %
([what was done](optimizations/volta-12x-amplify.md#23-december-2026-every-kernel-and-every-hand-off-again)).
On 2026-12-28 the last board began to share the first board's work on a long prompt. With fourteen smaller changes, at the same power and clocks, one chat
read a 128K prompt 36.8 % faster and wrote 3 to 6 % faster ([what was done](optimizations/volta-12x-amplify.md#28-december-2026-two-boards-read-a-long-prompt)).

The rows below are the November record on 1017, where each change was tested alone. MEASURED 2026-11-17 to 2026-11-19 at
150 to 200 W per card ([source](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md)).

| Change | Gave | Cost | Answers |
|---|---|---|---|
| A third pipeline stage on the fast engine | every one of the 15,360 routed experts at NVFP4 precision in card memory; first divergence from an all-native reference after a median of 208 tokens | a third stage does not make one request faster | rounding: measured by closeness |
| Scheduler spacing for three stages | without it **15 of 15 answers were wrong** | none | it is a correctness fix |
| Skip the middle stage's unused layers during early prompt chunks | prompt reads +10.4 % at 61K tokens, **+31.0 % at 248K**, +49.6 % at 426K | none found | identical |
| Release the allocator's cache only above the chunk size | prompt reads **+12.6 % at 61K**, +9.9 % at 93K | none found | identical |
| Submit the next step ahead of an empty one; no sleep after an answer | writing round -4.55 % short, -4.19 % at 128K | none | identical |
| Hold after a prompt's end | a short turn beside a 248K-token read finishes in 5.1 s, not 12.0 | none found | identical |
| The sparse index on the tensor cores | writing round -3.0 % at 128K | none | equal text in 22 of 22 |
| Four slots, then eight on 1214 | that many chats kept warm | summed speed stops growing at three requests: a pipeline step carries one | identical |
| *Lost:* one stage on the same eight cards with no pipeline | one request -3 %, three at once -41 %, long reads -26 % | - | - |
| *Lost:* an exact four-card sum | 2.2 times the library's cost, and answers farther from the reference, not nearer | - | rounding |

### DeepSeek Megaspeed Honeypot V-8 (eight cards, all experts on the cards) · [full table](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md)

DeepSeek-V4.1-Flash-1214. The release of 2026-12-26 has new kernels for writing and for reading and gives each expert
the form that its use pays for. Four of the steps, each MEASURED 2026-12-24 or 25 at 185 W per card in four boots, off, on, on, off, with the same
seven long answers every time:

- attention and dense products of a writing round in one small program each, a drafter that computes only the rows it reads, and some
  twenty more settings: a round after 1,024 tokens 22.9 to 19.1 ms;
- blocks handed between the boards by the cards' copy engines, the next block's inputs made while one computes: a prompt of 131,072 tokens
  22.5 to 19.6 s;
- cached memory given back every 8,192 rows and not every 2,048: 24.4 to 22.6 s;
- index search in two passes over packed keys, the rest of a round in joined launches, sums without NCCL: a round
  after 1,024 tokens 16.6 to 15.5 ms.

The first release, with every expert at 2.8 bits, MEASURED 2026-12-21, 185 W per card ([its table](optimizations/volta-8x-amplify.md)):

| Optimization | Gave | Cost | Answers |
|---|---|---|---|
| A six-row kernel for the EXL3 experts | writing **+22.3 %** after 1,024 tokens, +20.5 % after a long chat's follow-up | none | bitwise |
| A grouped kernel that uses each decoded strip for up to 64 rows | a follow-up's first token -7.75 %; the cold-read gain (54.5 to 41.1 s) is INCONCLUSIVE | none | bitwise |
| 57 settings carried over from the twelve-card engine | writing +7.7 % and +11.0 % | none | bitwise |
| *Lost:* decoding the weights with a lookup table | 1,722 against 240 microseconds a layer | - | - |
| *Lost:* three prompt chunks in flight | changed all seven reference answers | - | rounding |

### DeepSeek Megaspeed Honeypot V-4 (four cards, every expert native, all of them in host RAM) · [how it works](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/design.md)

DeepSeek-V4.1-Flash-1214. The cards have room for two fifths of the experts. MEASURED 2026-12-25 and 26, 200 W per card:

- **the experts on the cards follow the chat.** A round needs 400 to 730 experts and misses 18 to 79 of them, by kind of text;
- **the processor computes a missing expert where it lies**: 0.25 ms for the few rows of a round, where fetching it over PCIe takes
  0.69. The cards compute part of it meanwhile, so in a whole round it costs 0.20 ms: a round takes 13.2 ms and 0.20 for each one missing;
- **a long prompt fetches instead**, because one expert serves many rows there. Up to eight chunks go through a layer together, and a missing
  expert crosses PCIe once for all of them;
- **the next round is launched before the answer goes out**: the cards stand still 0.7 ms between two rounds.

What lost, each with its number: [the build's own list](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/tried.md).

### Volta sPLIt (eight cards, compressed experts) · [full table](optimizations/volta-split.md)

MEASURED 2026-11-03 to 11-05, 150 W per card, clock ceiling 1,522 MHz, milliseconds per verify round in mirrored
A/B arms. The plain port: 31.1 ms per round. The checkpoint: about 23.1 ms (ESTIMATE from the measured 23.2 to
23.4 and one further measured change).

| Optimization | Gave | Cost | Answers |
|---|---|---|---|
| Model Runner V2 (vLLM's newer runner, our port for this model) | **-2.76 ms per round** | 1.4 ms slower at one prompt length (32K), cause unknown | bitwise |
| Expert kernels: fast variants, then an "instruction diet" | -1.2 to -1.7 ms, then **-0.87 ms** | none | bitwise; the diet near-tie |
| Add the index only over the live context, not the maximum | -0.85 ms | none | exact |
| Keep the request in the batch across empty pipeline steps (port of Peuqui's [#1263](https://github.com/1CatAI/1CatRT/pull/1263)) | **-24.8 % of a round at 128K** | none | identical |
| Coupled sampled drafts (the idea is [TensorFold #25](https://github.com/Elevatormusic/TensorFold/pull/25)) | +14 % tok/s at temperature 1 | 0.3 ms per round | exact in distribution |
| Prefill skip: early prompt chunks skip layers they cannot reach | first token **-8.8 % at 32K, -31.5 % at 300K** | none | identical |
| Host hand-off between the boards (one NCCL setting) | first token **-13 to -14 %** | none | bitwise |
| Tiled and fused index scorers | decode -13.7 % at 300K; first token -9.5 % at 300K | none | bitwise; the fused one near-tie |
| Three chat slots, for their caches | chats taking turns: first token 20 to 49 s down to **0.6 to 0.9 s** | card memory | identical |
| *Lost:* fused prefill attention | first token -11.4 % | **not installed** | changes: a confident token moved |
| *Lost:* asynchronous scheduling; one tensor-parallel group of eight; 19 expert-kernel variants | +1.68 ms; 30.8 against 5.28 microseconds per sum; none faster | - | - |

### Volta Full NVFP4 (eight cards, every expert native, overflow in host RAM) · [full table](optimizations/volta-full-nvfp4.md)

MEASURED 2026-11-09, clock ceiling 1,522 MHz.

| Item | Result | Answers |
|---|---|---|
| Folding NVIDIA's NVFP4 pack to MXFP4 | 44,696,862,720 values bit-equal | exact |
| Experts split between the cards and host RAM | bit-equal to all on one card | exact |
| Per-stage card reserves from sampled peaks | a 498,099-token prompt reads in 326.6 s with no out-of-memory error | - |
| *Lost:* reading experts from host RAM in decode | about 975 microseconds per expert per layer | - |

This unoptimized reference build used the October model, 1017. Its lesson is the number in the last row.

### Volta Max uPLIft (eight cards, the most-used experts native) · [full table](optimizations/volta-max-uplift.md)

MEASURED 2026-11-09 to 11-13; the clock ceiling and power limit changed between test windows, so compare inside a
row.

| Optimization | Gave | Cost | Answers |
|---|---|---|---|
| Promote experts to native precision in order of use per byte, all on the cards | 6,087 of 15,360 experts native; 79 to 85 % of decode routes on them; the same next token as NVIDIA's NVFP4 pack on 95.1 % of compared tokens | card memory: every slot and every reserve costs native experts | rounding: measured by a preregistered closeness test |
| No host tier at all | general text 58 to 59 ms per round down to 33.4 | - | - |
| Group-plan kernel (one launch in place of a chain of tensor operations) | **-4.9 ms per round** | none | bitwise |
| Snapshot of the sliding-window state per slot | a follow-up after a changed reply: **0.69 s in place of 31 s** at 100K | 82 MB of host memory | identical to an ordinary cache hit |
| Prompt slots (two by default) | two together 158.7 tok/s (1.33 times one stream); three together 176.2 (1.48 times) | 267 to 553 fewer native experts; **quality not established** | identical to the same prompt alone |
| Fast prompt reading from compressed records | first read near 200K: 86 to 119 s where native reading took 155 to 165 s | **changes output from the first token; quality not established** | changes |
| *Lost:* a new decode kernel; 64 rows per weight load; a remote drafter | 0.000 ms predicted; slower; 42.6 ms per round against a 4.5 ms bar | - | - |

### Earlier builds · [full page](optimizations/earlier-builds.md)

DeepSeek-V4-Flash with llama.cpp (July 2026) found a silent corruption with quantized key caches and that fourteen
cards in a layer split are half as fast as eight. The first twelve-card port (October) found the legal cuts and ran
at 3 tok/s. The EXL3 engine build (1 November) found that keeping the Engram tables in RAM cut a cold first token
from 46 to 27 s.

## Part 5: The whole process of testing

The full method, as a reusable document, is [method/testing.md](method/testing.md). In brief:

1. **A rule is written before its data.** The arms, the figure that decides, the noise floor, and what counts as
   accept, as no measurable change, and as inconclusive. It is time-stamped and not edited afterwards.
2. **Predictions are recorded and scored.** A wrong prediction stays in the record as wrong.
3. **INCONCLUSIVE is never a pass.** "Could not check" and "found nothing wrong" are different results.
4. **The unit is the verify round**, not tokens per second, because tokens per second moves with the text.
5. **Mirrored arms and a measured noise floor.** OFF, ON, ON, OFF, each arm a fresh boot; the same configuration
   measured against itself sets the floor.
6. **A fenced window on a machine that also serves.** The serving build stops; the reference boots *in the same
   window*; one change per boot; the serving build is restored and checked.
7. **Two judges.** The identity judge (token ids equal to a same-window reference) for changes that claim the same
   arithmetic. The closeness judge (same next token, KL divergence, changed multiple-choice answers, against a
   reference that is itself run twice) for changes that alter rounding. Identity cannot show answers are good.
   Closeness cannot show closeness to the original model if the reference is a quantization.
8. **Every check is made to fail once before it is trusted:** on an answer spoiled on purpose, and on a real log.

**The other half of the method: do not test forever.** The rules above apply where a result is claimed; they are
not a reason to circle. Launch the proven upstream recipe first: in September a hand-built runtime decoded at 1.13
tok/s after days of testing, and the upstream recipe gave about 49 on the same cards that week. Read upstream
before planning: one plan assumed a 4-bit format could not help on Volta while v100-skinny already ran it at 77 %
of the read ceiling. And a test exists to decide something
([the long form](method/testing.md#0-before-any-of-this-launch-first-read-upstream-first)).

**What went wrong.** These are the most useful paragraphs on the page.

- *Our own checks spoiled test arms five times on one build.* A pattern for out-of-memory lines matched the
  memory limit's own announcement and refused a good boot. A worker count was doubled by a new log line. A witness
  read a process environment that the engine blanks. A probe replayed answers without their reasoning and measured
  cold reads. A witness failed a boot on a harmless warning. Each had passed its own tests. None had been run
  against a real log of the boot it would judge.
- *The equality judge accepted cut-off answers.* It compared two answers only as far as the shorter one. Removing
  a token from each of twelve references still printed "identical 12 of 12".
- *A cache returned wrong tokens after an edit.* A token cache under construction returned wrong ids on a hit when
  an edit removed the special token at its cut. Its check compared token counts, which matched.
- *Isolated kernel benchmarks were wrong in both directions.* One predicted 0.03 ms for a change that gave 0.42.
- *A cached answer is not a cold answer.* On the unmodified engine, a reply after a cache hit can differ from a
  cold read of the same prompt at near-tied tokens. A test that assumes otherwise fails correct code.
- *A slowdown its user caught first.* On 2026-11-06 one-stream decode on the serving build fell from about 130
  tok/s to about 21, and it was the person using it who noticed, not the campaign's checks. Use stopped until it
  was measured fixed. A serving build needs a speed check that runs without being asked.
- *A sum is not a rate.* "Four requests: 306.6 tok/s" was a sum of four rates. By wall clock it was 242.6.

**What an independent review found.** After the twelve-card build was serving, a second model was given the whole
record, read-only, and one question: what did we measure wrong? The cut-off judge, the token cache and the
sum-against-rate are its findings. It also showed that a time-budget finding was overstated by a factor of two;
the prediction was corrected before the test ran, and the test then matched the corrected figure (+9.9 %, where up to about 9 % was
predicted). The review worked because it could not change anything, and because it was handed receipts, not
conclusions.

## Part 6: When an optimization is likely to apply

The long form is [method/decision-table.md](method/decision-table.md). The short form:

| Your situation | Do this | Expect |
|---|---|---|
| The model fits one four-card board | tensor parallel 4, nothing else | the fast case |
| It needs two or three boards | one pipeline stage per board; never one tensor-parallel group across boards | one hand-off per step over PCIe; a third stage adds capacity, not single-request speed |
| It does not fit the cards at the precision you want | lower the precision of the least-used weights, or add a board. Do not fetch weights from host RAM in decode; with fast host memory the processor can compute the missing experts where they lie ([how](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/design.md#what-a-missing-expert-costs)) | about a millisecond per expert per layer if you fetch, 0.20 to 0.25 if the processor computes |
| One request at a time | the decode-round levers; synchronous scheduling | 31 ms down to 23 ms per round on our eight cards |
| Several long chats taking turns | one slot per chat, for its cache | seconds, not tens of seconds, to the first token |
| Several requests truly at once | slots up to the number of stages | 1.3 to 1.5 times one stream; little beyond. The aim was high total throughput from several long requests at once; on this engine a pipeline step carries one request, so the gain stops at the number of stages. Batched decode inside a step exists upstream ([#1482](https://github.com/1CatAI/1CatRT/pull/1482)) and is not in these builds |
| Prompts over 32K | keep-batch, the prefill skip, the transport setting, live-context index scoring | first token -9 to -31 %; decode round -10 to -25 % |
| A chat whose earlier turns come back slightly changed | snapshot the window state; keep system notes in place | 0.5 to 0.7 s in place of 11 to 31 s |
| Answers must be bit-identical | only the rows marked bitwise, exact or identical | you give up about 0.9 ms per round and part of the prompt-reading gain |
| Prose, not code | nothing here helps much: the drafter accepts 1 of 5 tokens on prose and 4 of 5 on code | 90 against 215 tok/s on the same engine |

## Part 7: How to build a custom kernel for sm_70

The guide is [method/kernel-building.md](method/kernel-building.md); the rules it distils, with sources, are in
[research/kernels/](research/README.md). The order:

1. **Size it first.** Time cannot be less than bytes read divided by about 720 GB/s, or operations divided by 125
   TFLOPS. Convert the saving to milliseconds per round. Under about 0.3 ms it cannot be measured in the server;
   do not spend a test on it.
2. **Attack in order:** remove work sized by capacity instead of live data; then cut launches and the gaps between
   them; only then cut bytes. Never add chains of small operations per layer: one attempt cost 6.9 ms per round.
3. **Write the numerics contract before the kernel:** bitwise if the order of every sum and the place of every rounding
   are kept, otherwise a stated tolerance and the near-tie gate. An autotuned configuration is a numerics change. So is
   adding partial results with floating-point atomics, which changes from run to run.
4. **Put it behind a switch that defaults off,** and prove that off means the old code.
5. **Test the test, then the kernel.** Break the kernel on purpose and require a fail; make sure the test's inputs let
   the changed part move the output. On [KernelBench](https://github.com/Infatoshi/kernelbench.com), Elliot Arledge's
   public benchmark of AI-written kernels, 11 of 40 kernels that had passed were wrong once a test could see their
   attention (UPSTREAM). Then every row count the server will send, the same buffers overwritten, twenty repeats, and
   `compute-sanitizer`.
6. **Let only the end-to-end A/B decide.**

What does not port from Ampere or Hopper: anything built on `cp.async`, `ldmatrix`, larger tensor-core tiles, FP8
or FP4 tensor modes, tile copies or warp-group multiplies. That includes FlashAttention-2 and later, Marlin, and
the FP8 and FP4 GEMM libraries. On Volta the pipeline is staged through registers by hand and the fragments are
loaded by hand. The idea of one kernel for a whole decode step does port in part; what KernelBench shows about it, and the
five tests that would settle it on a V100, are in
[the guide's last section](method/kernel-building.md#one-kernel-for-a-whole-step-what-kernelbench-adds). Pin CUDA 12: [CUDA 13.0 removed Volta](https://docs.nvidia.com/cuda/cuda-features-archive/index.html).

![Where the time of a decode round and of a prompt chunk goes on the twelve-card build](assets/time-budget.svg)

The figure is the November build's, and it is why the order above is the order. Half of a decode round is expert and dense multiplies at one row:
overhead per layer, not arithmetic. One seventh is outside any kernel.

## Part 8: The hardware, what it costs and what it gives

The parts list, with a link for every part, rough prices, the steps to build it, cooling options and photos, is its
own page:
**[the hardware list](hardware.md)**. This part is the argument for and against, mostly in the founder's own public
words.

**The idea.** From [his post of March 2026](https://www.reddit.com/r/LocalLLaMA/comments/1rql2f3/4_32_gb_sxm_v100s_nvlinked_on_a_board_best_budget/):

> Buy 4 32gb v100 sxm cards/heatsinks for 1600, get the aom sxm board and pex card for 750. That's 128gb of unified
> nvlink vram for 2400.

and from [the hardware update of November 2026](https://www.reddit.com/r/homelab/comments/1xoumr9/lawyers_v100_homelab_update_two_4card_sxm2_nvlink/):

> The core idea, which I've been banging on about for a while: SXM2 V100s on 4-card NVLink boards are still the
> cheapest big pool of fast VRAM I know of.

<p><img src="assets/photos/four-card-board-duct-fan.jpg" alt="A four-card SXM2 NVLink board under the inline duct fan that cools it" width="520"></p>

*One four-card board: 128 GB, NVLink between the four cards, cooled by a duct fan from above.*

**What you buy**, in short ([full list with links](hardware.md#the-parts)):

| Part | For one four-card board | Roughly, used, in 2026 |
|---|---|---|
| Tesla V100-SXM2-32GB modules | 4 | $450 to $700 each during the year; about $900 by November |
| Four-card SXM2 NVLink baseboard | 1 | $800 to $900 |
| PCIe switch card with SlimSAS ports, and SlimSAS cables | 1 or 2 cards, 4 cables | $125 to $220 a card (PCIe 3.0); about $530 for a PCIe 4.0 card that takes two boards |
| Heatsinks, thermal paste | 4 | $50 to $100 each when not sold with the card |
| A power supply with enough PCIe 8-pin cables | 1 | about $75 for a 2,000 W unit |
| A blower or a server chassis | 1 | a duct fan, or about $310 for a 4U chassis |
| A host with a free x16 slot per switch card, and ECC memory | | a 12-core workstation CPU and board, about $680 together |

**What it cost, and what it costs now.** The eight-card machine, in his words in November
([comment](https://www.reddit.com/r/homelab/comments/1xusbar/lawyers_v100_homelab_update_2_the_8x_v100_box_now/19sn8jhhqo59f/)):
"When I built it, about 5k. Maybe 450/v100, 800 per board. Now, probably 9-10k." Tom's Hardware, reporting the
build on 2026-11-09, found that "used V100 SXM2 32GB cards are now listed on eBay for about $900, more than double
the roughly $400 apiece from the post, and listings suggest prices are still climbing"
([article](https://www.tomshardware.com/tech-industry/artificial-intelligence/lawyer-builds-private-ai-server-with-eight-used-nvidia-v100-gpus-up-to-215-tokens-per-second-to-keep-legal-files-offline-costing-about-usd2-400-per-four-gpu-board)).
The value argument is weaker than it was in March, and it moves with the used market.

**What it gives.** 128 GB of card memory per board at 900 GB/s per card, with NVLink between the four. Two boards
run a 249 GB model with every expert in card memory at speeds a person can work at; three boards run it with every
expert at the precision of NVIDIA's NVFP4 pack. The data stays in the room.

**What it takes.** The drawbacks, each from the record:

| Drawback | The fact |
|---|---|
| **Power** | MEASURED on eight cards at a 150 W cap, from card and CPU counters with no wall meter ([his comment of 2026-11-06](https://www.reddit.com/r/LocalLLaMA/comments/1xoubyo/lawyer_with_too_many_gpus_part_4_deepseekv41flash/19s7cc0y1hxdu/)): "Idle: GPUs 458 W (about 57 W a card, yes it hurts) [...] Decode: GPUs about 965 W, CPU about 150 W, so about 1.1 kW". His bill: "Abt $80/month in power" at $0.16 per kWh. Twelve cards at a 200 W cap are a budget of 2.4 kW for the cards (ARITHMETIC). (An earlier comment of his gave 35 W idle per card; the measurement is later and governs.) |
| **Heat** | The same kilowatt leaves as heat: "they draw power. And throw off a lot of heat so they need their own room" ([comment](https://www.reddit.com/r/LocalAIServers/comments/1xouorj/8x_v100sxm232gb_in_late_2026_doing_real_work/19s7ixfgfphya/)) |
| **Cooling and noise** | The modules have no fans. "V100s work, but are less practical in that they require active cooling and a good bit more power" ([comment](https://www.reddit.com/r/LocalLLM/comments/1xoujte/crazy_ai_lawyer_deepseekv41flash_on_eight_2018/19s76vjl79ajo/)). A blower or a server chassis does it; neither is quiet, and we have no noise measurement to give you ([cooling options](hardware.md#cooling-options)) |
| **Age and the used market** | 2018 cards, bought used, at prices that more than doubled in 2026. "One GPU board's power connection had a burn mark. That board came out of the box. Check your connectors, people." Two host resets under load before the clocks were capped; a later run of faults that was probably one bad power supply ([what goes wrong](hardware.md#what-goes-wrong)) |
| **No FP8 or FP4 tensor cores** | Every low-bit format is unpacked in software ([part 2](#part-2-how-it-compares-with-newer-chips)). Prompt reading suffers most: 16,474 tok/s on twelve cards, after two months of kernels. On a 27B model, v100-skinny measured prompt reading about four times slower on four V100s than on one RTX 5090, at equal decode speed (UPSTREAM) |
| **PCIe and NVLink topology** | NVLink only inside a board of four. "v100s are stuck at pcie3. 4 card board max out at x8" ([comment](https://www.reddit.com/r/homelab/comments/1xoumr9/lawyers_v100_homelab_update_two_4card_sxm2_nvlink/19s73lsd7uchs/)). Everything larger is pipeline stages over PCIe, and the layout rules of [part 3](#part-3-how-it-was-made-to-work-under-1cat-vllm) are not optional |
| **Host memory matters too** | "One memory channel threw four uncorrected ECC errors, three of them while loading the model". The cure was a lower memory speed. The model's lookup tables alone want 110 GB of RAM, resident; our own engine keeps them as DeepSeek published them, 203 GB |
| **Driver and CUDA support are ending** | "NVIDIA R580, the last driver branch that still supports Volta. These cards are on borrowed time software-wise and I've made peace with that." CUDA 13.0 removed Volta from its compiler; PyTorch keeps it only in CUDA 12.6 builds ([announcement](https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290)); upstream vLLM dropped it. You will pin versions and live on a fork |
| **Your time** | Months of serving smaller models came first. Then seven weeks of work with coding agents (2026-10-30 to 12-21) took DeepSeek-V4.1 from "it runs" to the December numbers. The builder skill below exists to shorten that |

Per token, from the same measurement (cards and CPU only, one request at a time): "uncached input is about 0.13 kWh
per 1M tokens on 64K-128K prompts [...] code at about 200 tok/s is about 1.6 kWh per 1M output tokens, legal
writing at about 115 tok/s about 2.7 kWh, prose at about 90 tok/s about 3.5 kWh." A decode round costs the same
energy however many drafted tokens it keeps.

**Who it suits.** Someone who needs a large open model on their own premises, values memory per dollar over speed
per watt, can pin software versions, and serves one or a few users. It does not suit anyone who needs many
concurrent users, a quiet room, or a vendor to call. His own second thought, from
[a comment of May 2026](https://www.reddit.com/r/LocalLLaMA/comments/1tnn29i/update_on_12x32gb_sxm_v100_cluster_local_ai_for/oo2rv5s/):
"If i was starting over I guess maybe I would have gotten two 80gb a100s and an nvlink to start. But these I could
buy 2-3 at a time [...] I am positive newer architecture is easier and runs better. I wasted money on the way. But
I can't say these were a stupid decision at least."

## Part 9: The builder skill

**PLI Volta Builder** packages the method on this page as a skill for coding agents:
<https://github.com/ProprietaryLegal/pli-volta-builder>. It carries the research context and the rules of this
repository, and runs the same campaign in order: read upstream first; do the layout arithmetic; bring up a proven
recipe; build a test harness with strict judges; measure a time budget; prove each change alone under a rule
written before its data; write `sm_70` kernels by the kernel guide; ask for an independent review; research the
next lever; publish the losses with the wins. Since version 0.3 it also carries the staged campaign by which the
December 26 release of the eight-card build was made: many builders at once, each improvement proven alone on one
card, everything launched together, one bench on a quiet machine, then the pages, with a tested tool for each step.
Its automated optimization loop is borrowed, with credit, from the hill-climbing scripts published at <https://github.com/0xsero>. It builds nothing a person could not; it keeps an
agent from skipping the steps above.

When the layout leaves too little room for the weights, [PLI Custom Quant](https://github.com/ProprietaryLegal/pli-custom-quant)
takes the memory and time budgets from Volta Builder. It measures which experts the model uses on your texts,
how much each smaller form changes the result and where an extra bit helps most. The skill also covers dense
models. It includes the eight-card example above and a smaller one you can run on a processor.

## Part 10: Every final build and every source

**The engine:** [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it), version 5.2, in Rust and CUDA, one for all our models. It runs DeepSeek V4.1 Flash on four, eight and twelve cards, on twelve with pictures if you ask for them. Muse Glimmer 1.5 runs on one, two or four. Qwen4 runs on one, or on four with NVLink. To read pictures with Muse, or with Qwen4 on four cards, set `PICTURES=1`. Mistral 5 Nano answers on it while work on its speed continues.

**The builds** ([numbers](builds.md)):

- [DeepSeek Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4): twelve cards, 1214, every routed expert in the model's own 4-bit form on the cards. It runs on our own engine; the package on 1Cat-vLLM is in the same repository.
- [DeepSeek Megaspeed Honeypot V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4): eight cards, 1214, every routed expert in the model's own 4-bit form in host memory, 12,512 of 15,360 on the cards as well. It runs on our own engine.
- [Muse Glimmer Megaspeed Honeypot V-1 to V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB): one, two or four cards, Muse Glimmer 1.5 30B on our own engine, and the earlier package on 1CatRT.
- [Qwen4 Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB): four cards, 16 GB used of each, or one with 32 GB, Qwen4-35B-A3B in NVFP4: on our own engine (four cards need NVLink), and the earlier package on 1CatRT, on four cards with or without NVLink.
- [Mistral 5 Nano Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4): four cards, NemoChonk-Nano 95B in Mistral's own 4-bit weights, every expert on the cards.
- [DeepSeek Megaspeed Honeypot V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4): eight cards, 1214, all routed experts on the cards: nearly half in the model's own 4-bit form, the others in EXL3 at 2.4 bits on average.
- [DeepSeek Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4): four cards, 1214, every routed expert in the model's own 4-bit form in host memory, two fifths of them on the cards as well.
- [Inkling Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4): twelve cards, Inkling 2 Small, text only, on a text engine of our own.
- Superseded in December 2026, kept as a record: [Volta Max uPLIft](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e): eight cards, the most-used experts at NVFP4 precision. [Hugging Face package](https://huggingface.co/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4).
- Superseded: [Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017): eight cards, compressed experts, all on the cards.
- Superseded: [Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100): eight cards, every expert at NVFP4 precision, the overflow in host RAM.
- Earlier: [deepseek-v4-flash-v100](https://github.com/ProprietaryLegal/deepseek-v4-flash-v100), [swift-1.5-v100](https://github.com/ProprietaryLegal/swift-1.5-v100), [deepseek-v4.1-v100](https://github.com/ProprietaryLegal/deepseek-v4.1-v100) (a mirror of Phil Tompkins' engine), [the V100 notes in pli-labs](https://github.com/ProprietaryLegal/pli-labs/tree/main/research/v100).
- Sister work on two DGX Sparks, a different chip: [DGX Megaspeed Honeypot](https://github.com/ProprietaryLegal/DGX-MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2). Before it, retired on November 5, 2026: [DGX sPLIce](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload).

**In this repository:** [builds.md](builds.md) · [the hardware list](hardware.md) ·
[optimizations/](optimizations/README.md) · [what did not work](optimizations/what-did-not-work.md) ·
[the testing method](method/testing.md) · [the kernel guide](method/kernel-building.md) ·
[the decision table](method/decision-table.md) · [the source research](research/README.md) ·
[every external source](sources.md) · [credits](CREDITS.md).

**Upstream, where the work that matters most lives:** [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6) · [1CatRT](https://github.com/1CatAI/1CatRT) ·
[v100-skinny](https://github.com/dnv2003/v100-skinny) · [vLLM](https://github.com/vllm-project/vllm).

*Published by [PLI Labs](https://proprietarylegal.ai/labs.html), the open research arm of Proprietary Legal
Intelligence. Corrections are welcome as issues on this repository.*
