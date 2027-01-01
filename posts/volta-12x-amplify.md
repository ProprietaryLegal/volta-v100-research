# DeepSeek Megaspeed Honeypot V-12 and the pause in the middle of an answer

Nick Mermiges, Esq., PLI Labs · December 26, 2026

Updated January 1, 2027

This post is about our package on 1Cat-vLLM. Since December 29, 2026 the build runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine). There a new prompt of 131,072 tokens gets its answer started after 8.0 seconds, and we saw 373 tokens a second on code and 222 on prose ([every figure](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md)).

An answer is coming across your screen. Somebody else hands the server a long file. How long do you have to sit there before the next word appears?

We put that question to DeepSeek Megaspeed Honeypot V-12, our build of DeepSeek V4.1 Flash 1214 on twelve Tesla V100 cards. With one chat writing prose, cutting the read into smaller pieces reduced the longest pause from 900 milliseconds to 149.

## Who gets the next turn?

The cards come four to a board. Each board runs a section of the model. Between them they hold all 15,360 experts, the small networks DeepSeek calls on as it writes. We kept the exact four-bit values in the published NVFP4 pack. A request visits all three boards in order.

The server can keep eight conversations ready. But a board that is busy reading a long document can keep another conversation waiting. We cut a long read into pieces of about 30 milliseconds. Between pieces we let every writer take a turn.

On December 27 we sent a prompt of 128,000 tokens while the server was writing. We ran four laps with slicing on, off, off and on. The answers matched over the parts we could compare. We ran one more lap with slicing on to measure the variation in pauses.

With one writer, the read took 20.11 to 20.14 seconds without slicing and 14.20 to 14.37 with it. The writer went from about 56 to 72 tokens a second. With three writers, the worst pause fell from 923 to 79 milliseconds, though the writers together lost a little speed.

## What one person sees

In the [December 28 speed tests](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/speed-1214.md), a single new prompt of 131,072 tokens took 9.0 seconds to get an answer started. Once it started, we saw 340.2 tokens a second on code and 191.4 on prose.

We limited eight cards to 185 watts and four to 200 watts. Memory ran at 1,053 MHz on eight cards and 877.5 MHz on four. We report medians of two or three cold runs with thinking off and 1,024 output tokens, taking the most likely token each time.

Even a greeting can go wrong. Without a system prompt, 17 of 36 short greetings produced stray tags or line breaks. We have no benchmark score for the answers of this package. On our own engine the same model scored HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 % and MATH-500 97.0 % on December 29, 2026 ([how](../builds.md#volta-12x-amplify)).

## Running it

Start with [the repository and its three commands](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4#run-it). They clone our own engine and run one script. You need three NVLink boards of four 32 GB V100 SXM2 cards, an NVIDIA driver from 570 to 580, CUDA 12.8, g++ 13, Rust, 256 GB of memory and 1.1 TB of disk. The script builds the engine, fetches 510 GB of DeepSeek's own weights, checks every file, packs them for the cards and starts the server. The package on 1Cat-vLLM has [steps of its own](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4#run-the-package).

[All build notes](index.md)
