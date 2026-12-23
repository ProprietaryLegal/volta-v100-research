# Volta V100 research

**How to run a large 2026 language model on Tesla V100 cards from 2018: what works, how fast, on how many cards, and
which repository to clone.** Behind that: every speed change that won or lost, the testing method, how to write a
kernel for this chip, and the parts list.

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

## What works today

As of 2026-12-23. Every figure is MEASURED on our own cards unless its cell says otherwise, and is copied from the
build's own page.

| Cards | Build | What it serves | Writing, one request | Reading a long prompt | Can you start it from the public files? |
|---|---|---|---|---|---|
| **4** (one board) | [Swift 1.5 on four V100s](https://github.com/ProprietaryLegal/swift-1.5-v100) | Swift 1.5, a 27B model | 248 tok/s after a 12K-token prompt, 204 after 96K | 96K tokens: first token after 41.6 s | **Yes, the easiest.** A stock 1Cat-vLLM wheel and two downloads |
| **8** (two boards) | [Volta sPLIt](https://github.com/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4) | DeepSeek-V4.1-Flash-1017, experts at about 2 bits | after 128K: 183 tok/s code, 111 legal text | 128K: 2,200 tok/s, first token after 59 s | **Yes, built from source.** Public weights and 59 patches in order; one chat at a time |
| **8** | [Volta Max uPLIft](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4) | 1017, the most-used experts at NVIDIA's 4-bit NVFP4 | after 128K: 148 tok/s code, 79 legal text | 128K: 2,727 to 3,145 tok/s, first token after 43.8 s | **Yes, built from source.** The Volta sPLIt engine, this repository's patches and one 556 GB package; 181 GB of host memory beyond the model's lookup tables |
| **8** | [Volta 8X AmPLIfy](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4) (new, 2026-12-21) | DeepSeek-V4.1-Flash-1214, every expert at 2.8 bits (EXL3) | after 1K: 150 tok/s; after 128K: 140 | 131K: 4,546 tok/s, first token after 28.8 s (observed; its own rule left this one unproven) | **Not yet.** Its kernels, packer and loader are public; some engine modules it needs are not |
| **12** (three boards) | [Volta 12X AmPLIfy](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4) (2026-12-20) | 1214, every expert at NVFP4 | after 128K: 214 tok/s code, 112 prose | 128K: 8,220 tok/s, first token after 15.9 s | **Not as published.** Its engine files and kernel sources are public; the weight converters and the conversation store are not |

Each row has its own model, date, text and power settings ([builds.md](builds.md)), so the rows are not a ranking.
*tok/s* is tokens per second; a token is about three quarters of a word. *Experts* are the parts of the model that take
most of its memory. Code comes out faster than prose because a small helper model guesses the next five tokens, and it
guesses code better. No benchmark of answer quality has been run on either 1214 build; the 1017 builds' scores are in
[builds.md](builds.md).

### Which one to clone

- **One board of four cards:** [swift-1.5-v100](https://github.com/ProprietaryLegal/swift-1.5-v100). It runs on an
  unmodified 1Cat-vLLM release, so it also proves your hardware before you build anything.
- **Two boards:** [Volta sPLIt](https://github.com/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4).
  Volta Max uPLIft is built on the same engine, so nothing is wasted if you move to it.
- **Three boards, or a kernel of your own:** read the two AmPLIfy repositories for their kernels, with
  [the kernel guide](method/kernel-building.md).
- **No cards yet:** [the hardware list](hardware.md).

**Four things to know first**

1. Volta needs CUDA 12 and driver branch 580. CUDA 13 removed it.
2. The engine is [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), a fork; upstream vLLM no longer supports these cards.
3. Keep tensor parallelism inside a board of four and put one pipeline stage on each board. Only the four cards of a
   board share fast links.
4. Test card-to-card copies on your own host before you trust an answer. On ours, direct copies between cards behind
   two PCIe root ports lost words with no error message ([what goes wrong](hardware.md#what-goes-wrong)).

## The map

The code of each build is in that build's own repository; this one holds the documents. For the whole story in one
page, read [index.md](index.md), also the front page of the [website](https://proprietarylegal.github.io/volta-v100-research/).

| Path | What it is |
|---|---|
| [index.md](index.md) | The post: Volta's architecture, how it compares with newer chips, how it was made to work under 1Cat-vLLM, every optimization, the testing method, when each optimization applies, how to build a kernel, the hardware and its drawbacks |
| [builds.md](builds.md) | Every final build with its link, what it runs on and its headline measured numbers |
| [hardware.md](hardware.md) | The hardware list: the parts for a four-card SXM2 NVLink board and its host, a link for every part, rough prices, how to build it, cooling options, photos, what goes wrong |
| [optimizations/](optimizations/README.md) | One page per build with its full table of what was adopted and what lost; [what-did-not-work.md](optimizations/what-did-not-work.md) across all builds |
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
<https://github.com/ProprietaryLegal/pli-volta-builder>.

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence. PLI
builds AI around an organization's own work product. If you want private, on-premises model serving of your own,
from choosing the hardware to the measured stack, we consult on exactly that:
[proprietarylegal.ai](https://proprietarylegal.ai).

## Licence

Original documentation and code are Apache-2.0 ([LICENSE](LICENSE)); see [NOTICE](NOTICE). Third-party work is
linked and credited, not copied ([CREDITS.md](CREDITS.md)). No model weights, compiled libraries, routing data or
prompt corpora are distributed here.
