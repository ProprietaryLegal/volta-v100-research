# Volta V100 research

![Volta V100 research: every win, and every loss. What a V100 can do, how to write kernels for it, how to test them, and the parts list](assets/banner.png)

**How to run a large 2026 language model on Tesla V100 cards from 2018: what works, how fast, on how many cards, and
which repository to clone.** Behind that: every speed change that won or lost, the testing method, how to write a
kernel for this chip, and the parts list.

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

[Notes from the V100 builds](posts/index.md) — the choices we made, what worked and what each choice cost.

## What works today

**Version 5.2 of our engine, January 1, 2027.** Qwen4 now also runs on one card with 32 GB. DeepSeek runs on twelve cards and, with the routed experts in host memory, on eight. On four cards it runs too, and we are still making it faster. On twelve cards it reads pictures if you ask for it. The DeepSeek measurements on our engine are from January 1, those of Muse from December 30, those of Qwen4 from December 31 on four cards and from January 1 on one.

As of 2027-01-01. Every figure is MEASURED on our own cards unless its cell says otherwise, and is copied from the
build's own page.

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
most of its memory. In the DeepSeek builds, a small helper model guesses the next five tokens. It guesses code better than prose. On our own engine the twelve-card build scored HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 % and MATH-500 97.0 % on December 29, 2026 ([how](builds.md#volta-12x-amplify)).

### Which one to clone

- **One, two or four cards, on our own engine:** [the engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it) with Muse Glimmer 1.5: `scripts/muse.sh 0`, or two or four card numbers. With Qwen4 on one card of 32 GB: `scripts/qwen4.sh 0`.
- **One, two or four cards, on 1CatRT:** [the earlier Muse package](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB#run-the-package). The cards that you name decide.
- **One board of four cards:** [swift-1.5-v100](https://github.com/ProprietaryLegal/swift-1.5-v100). It runs on an
  unmodified 1Cat-vLLM release, so it also proves your hardware before you build anything.
- **Four cards of 16 GB, with or without NVLink:** [Qwen4 Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB), measured on 32 GB cards held to 16 GB; a user has run it on four real 16 GB cards.
- **One board, a big model and little memory:** [Mistral 5 Nano Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4): it lies whole on the four cards, and 32 GB of memory are enough.
- **One board, a big model and much memory:** [DeepSeek Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4): 308 GiB of memory, and how fast it is decides the speed.
- **Two boards and much memory:** [DeepSeek Megaspeed Honeypot V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4#run-it), every expert in the original 4-bit form, on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): 501 GB of memory.
- **Two boards and little memory:** [DeepSeek Megaspeed Honeypot V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4).
- **Three boards for Inkling 2 Small** — [Inkling Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4).
- **Three boards for DeepSeek** — [DeepSeek Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4). It runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): clone that one.
- **A kernel of your own:** read the `kernels/` folders of the DeepSeek builds, with [the kernel guide](method/kernel-building.md).
- **No cards yet:** [the hardware list](hardware.md).

**Four things to know first**

1. Use CUDA 12.8 and a driver supported by the build. Branch 580 is the last for Volta.
2. DeepSeek on four, eight or twelve cards runs on our own [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine), in Rust and CUDA. It also runs Muse Glimmer 1.5 on one, two or four cards, and Qwen4 on one or on four with NVLink. Mistral 5 Nano answers on it while work on its speed continues. The earlier DeepSeek packages use 1Cat-vLLM, a fork of vLLM by 1CatAI ([its last release, v1.6.1](https://github.com/1CatAI/1CatRT/tree/release/v1.6)). Upstream vLLM no longer supports these cards. Inkling has its own text engine. NemoChonk and the earlier packages of Qwen4 and Muse Glimmer run on [1CatRT](https://github.com/1CatAI/1CatRT), 1CatAI's engine in Rust, which succeeded the fork at version 2.
3. Keep tensor parallelism inside a board of four and put one pipeline stage on each board. Only the four cards of a
   board share fast links.
4. Test card-to-card copies on your own host before you trust an answer. On ours, direct copies between cards behind
   two PCIe root ports lost words with no error message ([what goes wrong](hardware.md#what-goes-wrong)).

## The map

The code of each build is in that build's own repository, our engine in [its own](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine); this one holds the documents. For the whole story in one
page, read [index.md](index.md), also the front page of the [website](https://proprietarylegal.github.io/volta-v100-research/).

| Path | What it is |
|---|---|
| [index.md](index.md) | The post: Volta's architecture, how it compares with newer chips, how it was made to work under 1Cat-vLLM, every optimization, the testing method, when each optimization applies, how to build a kernel, the hardware and its drawbacks |
| [builds.md](builds.md) | Every final build with its link, what it runs on and its headline measured numbers |
| [hardware.md](hardware.md) | The hardware list: the parts for a four-card SXM2 NVLink board and its host, a link for every part, rough prices, how to build it, cooling options, photos, what goes wrong |
| [optimizations/](optimizations/README.md) | Changes we kept and changes we dropped, including [lessons from earlier builds](optimizations/what-did-not-work.md) |
| [method/testing.md](method/testing.md) | The testing method as a reusable document, including what went wrong with it |
| [method/kernel-building.md](method/kernel-building.md) | How to build a custom kernel for sm_70 |
| [method/decision-table.md](method/decision-table.md) | When a given optimization is likely to apply, keyed on your situation |
| [research/](research/README.md) | The source research: the Volta architecture notes, the kernel research, the eight-card time budget; each file with its origin |
| [sources.md](sources.md) | Every external source with its link |
| [CREDITS.md](CREDITS.md) | Whose work this stands on, by public handle, with links |
| `tools/check_links.py` | The link checker this repository is verified with |

## How to read the numbers

Every number is labelled **MEASURED** (on our hardware, with its date, power limit and clock ceiling), **UPSTREAM**
(someone else's, linked) or **ESTIMATE** (arithmetic, with its basis). An estimate or a plan is never written as a
result. A configuration that did not pass its own rule says "quality not established". The failures are told as
plainly as the wins.

## Checking this repository

```sh
python3 tools/check_links.py             # every internal link and heading anchor
python3 tools/check_links.py --external  # also request every external link once
```

The site is plain GitHub Pages with a stock theme (`_config.yml`, one small stylesheet in `assets/css/`). To build it
locally with the same toolchain GitHub uses:

```sh
mkdir -p _site
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/src:ro" -v "$PWD/_site:/out" -e PAGES_REPO_NWO=OWNER/REPO \
  --entrypoint /bin/sh ghcr.io/actions/jekyll-build-pages:v1.0.13 \
  -c 'cd /tmp && github-pages build -s /src -d /out'
```

## The builder skill

The method behind these builds is packaged as a skill for coding agents, **PLI Volta Builder**:
<https://github.com/ProprietaryLegal/pli-volta-builder>. It leads from what fits on your cards over the first launch to
a staged campaign with many builders at once, one bench and the pages.

If the model and the chats will not fit, use [PLI Custom Quant](https://github.com/ProprietaryLegal/pli-custom-quant).
It measures what each smaller form costs, chooses a mix for the available memory and checks the result
against the original. It sends work on missing or slow kernels back to Volta Builder.

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence. PLI
builds AI around an organization's own work product. If you want private, on-premises model serving of your own,
from choosing the hardware to the measured stack, we consult on exactly that:
[proprietarylegal.ai](https://proprietarylegal.ai).

## Licence

Original documentation and code are Apache-2.0 ([LICENSE](LICENSE)); see [NOTICE](NOTICE). Third-party work is
linked and credited, not copied ([CREDITS.md](CREDITS.md)). No model weights, compiled libraries, routing data or
prompt corpora are distributed here.
