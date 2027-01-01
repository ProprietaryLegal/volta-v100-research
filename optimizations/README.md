# Optimizations, build by build

The newest builds keep their notes in their own repositories. Each page covers the changes we tried, what we kept and why.

| Page | Build | Cards |
|---|---|---|
| [Engine design](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/DESIGN.md) and [measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#how-fast) | V100 Megaspeed Honeypot engine, version 5.1. DeepSeek V-12 takes text, and pictures with `PICTURES=1`. Muse Glimmer V-1 to V-4 takes text and pictures. DeepSeek measured January 1, 2027 | 12 for DeepSeek, 1, 2 or 4 for Muse |
| [What worked](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md) | DeepSeek Megaspeed Honeypot V-8 with 7,449 experts at the original precision and the rest in EXL3 | 8 |
| [What we changed in the engine, and what it gained](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/docs/kernels.md) | Muse Glimmer Megaspeed Honeypot V-1 to V-4, on 1CatRT | 1, 2 and 4 |
| [What we changed in the engine, and what it gained](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/docs/kernels.md) | Qwen4 Megaspeed Honeypot V-4, the package on 1CatRT: Qwen4-35B-A3B on four 16 GB cards | 4 |
| [What we changed in the engine, and what it gained](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/blob/main/docs/kernels.md) | Mistral 5 Nano Megaspeed Honeypot V-4: NemoChonk-Nano 95B on four cards, on 1CatRT | 4 |
| [What worked and what lost time](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/what-worked.md) | Inkling Megaspeed Honeypot V-12: Inkling 2 Small on twelve cards | 12 |
| [volta-12x-amplify.md](volta-12x-amplify.md) | DeepSeek Megaspeed Honeypot V-12, the package on 1Cat-vLLM: every expert at NVFP4 precision on the cards. Since 2026-12-29 the build runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) | 12 |
| [volta-8x-amplify.md](volta-8x-amplify.md) | DeepSeek Megaspeed Honeypot V-8, first release (2026-12-21): every expert at 2.8 bits (EXL3), all on the cards | 8 |
| [how it works](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/design.md), [what was tried](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/tried.md) (in its repository) | DeepSeek Megaspeed Honeypot V-4: every expert at NVFP4 precision in host RAM, two fifths on the cards as well | 4 |
| [volta-split.md](volta-split.md) | Volta sPLIt: every expert from a compressed record, all on the cards | 8 |
| [volta-max-uplift.md](volta-max-uplift.md) | Volta Max uPLIft: the most-used experts at NVFP4 precision, all on the cards | 8 |
| [volta-full-nvfp4.md](volta-full-nvfp4.md) | Volta Full NVFP4: every expert at NVFP4 precision, the overflow in host RAM (a reference build) | 8 |
| [earlier-builds.md](earlier-builds.md) | The builds before these: llama.cpp, the first twelve-card port, the EXL3 engine, one board, Swift 1.5 | 4 to 12 |
| [what-did-not-work.md](what-did-not-work.md) | Experiments from earlier builds grouped by why they lost | |

Headline numbers of each build: [../builds.md](../builds.md). When a given optimization is likely to apply to your
machine: [../method/decision-table.md](../method/decision-table.md).
