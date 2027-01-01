# The builds

Every build of PLI Labs on Tesla V100 (Volta, sm_70) cards: its link, what it runs on, its numbers, and whether you can
start it from the public files. The [front page](index.md#what-works-today) has the same builds in one table. Each is
described on its own; what was tried and what lost is on its page under [optimizations/](optimizations/README.md).

The number in a V100 Megaspeed Honeypot name is the number of cards. The DeepSeek Megaspeed Honeypots V-12, V-8 FP, V-8 and V-4 serve **DeepSeek-V4.1-Flash-1214** (December 2026; V-12, V-8 and V-4 were called Volta 12X, 8X and 4X AmPLIfy until December 28). Three earlier DeepSeek builds serve the version before it,
**1017**. Both have 40 layers, 384 routed experts per layer, the DSpark drafter (a small model that proposes five tokens
ahead) and the Engram memory (large lookup tables kept in host memory).

Every number is **MEASURED** on our hardware with its date, power limit and clock ceiling, unless it says
**UPSTREAM** (someone else's, linked) or **ESTIMATE** (arithmetic). "Quality not established" means no accuracy test
has run on that configuration. tok/s is tokens per second; "prefill" is prompt reading; a *slot* keeps one
conversation's memory (its KV cache) on the cards, so that the next turn reads only what is new.

## Muse Glimmer 1.5 30B on our own engine, on one, two or four cards

**V100 Megaspeed Honeypot V-1 to V-4** runs on our own engine.

[The engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) · [how to run it](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it) · [its measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#how-fast)

Muse Glimmer 1.5 30B, a dense model, in Meta's own NVFP4 weights with Meta's drafter, on the same engine that runs DeepSeek on twelve cards. It takes text and pictures, calls tools and gives structured output. Two or four cards that share the model need NVLink between them.

**MEASURED on December 29, 2026.** Over HTTP, 185 W a card, memory at the stock 877 MHz on one card and at 1,053 MHz on two and four. The middle of two runs, on four cards one run. Writing is one chat of about 1,000 tokens at temperature 0.

- **Writing.** Code / prose: one card 115 / 84 tok/s, two 250 / 164, four 403 / 281.
- **Several chats** of 4,000 tokens, prose, law, code and reasoning by turns: one card writes 4 together at 293 tok/s, two write 16 at 943, four write 16 at 1,505.
- **Reading.** 30,000 tokens: one card 1,196 tok/s, two 2,339, four 4,600. A next turn of 900 tokens starts after 0.98, 0.52 and 0.27 s.
- **Can you start it?** Yes: `git clone` and `scripts/muse.sh` with the numbers of the cards. Use `PICTURES=1 scripts/muse.sh 0` for pictures on one card. It needs 32 GB cards, a driver from 570 to 580, CUDA 12.8, g++ 13, Rust, 24 GB of free memory and 45 GB of disk.
- **Limits.** One machine. We did not test the model's answers for quality.

## V100 Megaspeed Honeypot V-1 to V-4: Muse Glimmer 1.5 30B on one, two or four cards

[Serving build](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB) · [Installation](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/RUNNING.md) · [What we changed](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/docs/kernels.md) · [What is left to do](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/ROADMAP.md)

Muse Glimmer 1.5 30B, a dense model of 52 layers, in Meta's own NVFP4 weights with Meta's drafter, for one, two or four V100 cards of 32 GB. The engine is [1CatRT](https://github.com/1CatAI/1CatRT), 1CatAI's server in Rust, with changes of ours. All cards work on every layer.

**MEASURED on December 28, 2026.** Power limit 200 W a card, memory clock 1,053 MHz, no other program on the cards, every figure the mean of two runs. 1CatRT v2.1.0 answered the same questions on the same cards at the same power limit. Writing is one chat of about 1,000 tokens at temperature 1, the model's own setting, and low reasoning effort. [All measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB#measurements).

- **Writing.** One card 106 tok/s, two 196, four 329, the mean of four kinds of text; on four cards 246 for prose and 325 for code. At temperature 0 four cards write code at 380 tok/s. At temperature 1, 1CatRT v2.1.0 gives 233 on four.
- **Several chats.** Four cards write 16 chats together at 1,266 tok/s.
- **Reading.** For 29,952 tokens, one card reads at 1,292 tok/s, two at 2,480 and four at 4,602. Four cards read 119,846 tokens at 3,952 tok/s, first token after 30.3 s. 1CatRT v2.1.0 reads it at 3,596 on four.
- **Limits.** One machine, one day. We did not test the model's answers for quality.

## V100 Megaspeed Honeypot V-4: Qwen4-35B-A3B on four 16 GB cards

Short: Qwen4 Megaspeed Honeypot V-4. Until December 28, 2026: V100-4x16GB-Qwen4-35B-A3B-NVFP4.

[Serving build](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB) · [Installation](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#run-it) · [What we changed in the package](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/docs/kernels.md) · [What is left to do](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/ROADMAP.md)

With NVLink it runs on our own [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) since December 31, 2026, in RadixArk's NVFP4 weights or [ours](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4), with Inco AI's DFlash 2 drafter.

**MEASURED on December 31, 2026** on four V100-SXM2-32GB cards, each held to 16,144 MiB, 185 W a card, memory clock 1,053 MHz, over HTTP, every figure the mean of two runs, code in one chat of four, RadixArk's weights. [More measurements, and the same with our weights](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#speed).

- **Reading.** A cold prompt of 120,000 tokens: 19,389 tok/s, first token after 6.2 s.
- **Writing.** One chat of about 1,000 tokens at temperature 0: code 663 tok/s, legal text 589, prose 539. Four chats of 8,000 tokens that all write code: 1,227 together.
- **Next turn.** About 1,000 new tokens after 61,000: first token after 0.09 s.
- **On one card with 32 GB,** MEASURED on January 1, 2027, with version 5.2 of the engine, 200 W, memory clock 1,053 MHz, every figure the mean of two runs: a cold prompt of 120,000 tokens 6,536 tok/s, code 288 tok/s, legal text 246, prose 230, four chats of 8,000 tokens together 579, next turn after 0.19 s. Room for 268,640 tokens of chats. No pictures.
- **Limits.** Room for 296,816 tokens of chats on four 16 GB cards. It needs an NVLink between each pair of the four cards. We have not run it on 16 GB cards themselves.

### The package on 1CatRT, December 27, 2026

Qwen4-35B-A3B (a mixture of experts) in RadixArk's NVFP4 weights with Inco AI's DFlash 2 drafter, for four V100 cards of 16 GB. The engine is [1CatRT](https://github.com/1CatAI/1CatRT), 1CatAI's server in Rust, with changes of ours. The scripts look at the links between the cards. With NVLink every card works on every layer. Without it each card holds a run of the layers, or `LAYOUT=tensor` puts all cards on every layer there too.

**MEASURED on December 27, 2026** on four V100-SXM2-32GB cards, each held to 16,144 MiB, which is what the driver gives on a real 16 GB card. 185 W a card, memory clock 1,053 MHz, the other model servers on the machine stopped, every figure the mean of two runs unless it says one. "Without NVLink" is the same board with its links switched off in the engine. 1CatRT v2.1.0 answered the same questions on the same cards. Writing is prose, law and code in one chat of about 1,000 tokens at temperature 0. [All measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#measurements).

- **Without NVLink, layers split.** A cold prompt of 149,194 tokens: 9,746 tok/s, first token after 15.3 s; 1CatRT v2.1.0 reads it at 1,229. Writing 186 to 251 tok/s, against 172 to 199. Four chats of 8,000 tokens together 600, against 379; one or two of them are no faster than in v2.1.0. Text only.
- **Without NVLink, `LAYOUT=tensor`.** The same prompt at 2,341 tok/s, writing 218 to 266. It takes pictures, and it repeats a passage from 55,000 tokens back at 618 tok/s, where v2.1.0 and the split give 222.
- **Two pairs of cards, NVLink inside each pair, `LAYOUT=tensor`, directly over PCIe.** A cold prompt of 29,366 tokens: 6,332 tok/s, writing 304 to 363. These were other cards, with mixed power limits and memory clocks ([conditions](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#directly-over-pcie)).
- **With NVLink.** A cold prompt of 115,395 tokens: 16,660 tok/s, first token after 6.9 s. Writing 428 to 541 tok/s. On ordinary text that is as fast as 1CatRT v2.1.0, not faster. A passage from 80,000 to 225,000 tokens back is repeated 2.1 times as fast (the farthest in one run).
- **Four chats writing code.** On December 29, 2026, at temperature 0 with 8,000 tokens each, the mean of four runs was 1,074 tok/s together with NVLink and 481 without it, layers split. With NVLink, a turn of 892 tokens after 55,492 starts after 0.15 s.
- **Limits.** We measured on 32 GB cards. A user has [run it on four real 16 GB cards](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#on-real-16-gb-cards) with NVLink. We tested the PCIe settings by turning off NVLink in the engine. We have yet to test on cards that lack it. We did not test the model's answers for quality.

## V100 Megaspeed Honeypot V-4: Mistral 5 Nano (NemoChonk 95B)

Short: Mistral 5 Nano Megaspeed Honeypot V-4.

[Serving build](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4) · [Installation](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/blob/main/RUNNING.md) · [What we changed](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/blob/main/docs/kernels.md) · [What is left to do](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/blob/main/ROADMAP.md)

NemoChonk-Nano 95B (Mistral 5 Nano, a mixture of experts) on the four 32 GB V100-SXM2 cards of one NVLink board, in Mistral's own MXFP4 weights. The engine is [1CatRT](https://github.com/1CatAI/1CatRT), 1CatAI's server in Rust, with 18 kernels of ours.

**MEASURED on December 27, 2026.** 200 W a card, memory clock 1,053 MHz, nothing else running, every figure the mean of two runs. 1CatRT v2.1.0 answered the same questions on the same cards. [All measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4#measurements).

- **Reading.** A cold prompt of 115,808 tokens: 14,478 tok/s, first token after 8.0 s; 1CatRT v2.1.0 reads it at 9,582. At 15,040 tokens we measured 15,271 tok/s and 1CatRT v2.1.0 read at 9,916. A follow-up of 1,200 tokens in a chat of 174,526 starts after 0.13 s.
- **Writing.** After about 1,000 tokens at temperature 0, one chat writes code at 324 tok/s and prose at 295. With 8,000 tokens each, 24 chats write 1,552 tok/s together on a mix of prose, law, code and reasoning. On December 29 at temperature 0 they wrote 1,583 together on code.
- **Limits.** One machine, December 27 and 29. The model is a preview, and we did not test its answers for quality.

## V100 Megaspeed Honeypot V-12: Inkling 2 Small on twelve cards

Short: Inkling Megaspeed Honeypot V-12. Until December 28, 2026: Volta 12X AmPLIfy.

[Serving build](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) · [Model files](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) · [Installation](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/RUNNING.md) · [The second question](posts/inkling-2-small.md)

We built a text server for twelve 32 GB V100-SXM2 cards. Each group of four shares work over NVLink. The input, middle and output groups hold 17, 16 and 15 layers respectively. We kept the experts in NVFP4 and calibrated the dense weights at 8 or 9 bits. See [the design](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/design.md) and [the changes we kept and dropped](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/what-worked.md).

**MEASURED on December 26, 2026.** We measured these speeds before two repairs to the drafter, one of a timing fault that could stop the server; four chats on code were measured on December 29 with both repairs in. The input and middle groups were limited to 185 W per card and the output group to 200 W. Memory clocks were 1,053 MHz on the outer groups and 877 MHz in the middle. We used local HTTP requests on one machine. [All measurements and conditions](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4#measurements).

- **Reading.** The answer began after 11.56 seconds for a cold prompt of 128,000 tokens. A follow-up with 877 new tokens took 0.279 seconds and one with 4,181 took 0.807 seconds. Each figure averages three trials with Title 28 of the United States Code.
- **Writing.** With 127,642 tokens at the opening of the chat, we measured 277 tok/s on law and 383 on code. We averaged two questions each at temperature zero, with up to 500 output tokens. With four legal prompts at the same length and temperature, the combined rate averaged 554.5 tok/s over two runs of 768 output tokens per chat; repeated once on December 29, 572.9. Four chats on code wrote 788.5 together.
- **Limits.** Up to 425,000 tokens including the answer in each chat. Eight active turns share 1,398,080 token positions on the cards. In a separate arithmetic check on an RTX 3090, the next token agreed with the maker's FP32 result at 97.23% of 5,124 positions in one public opinion. We did not grade legal answers.

<a id="volta-12x-amplify"></a>

## V100 Megaspeed Honeypot V-12: DeepSeek V4.1 Flash on twelve cards

Short: DeepSeek Megaspeed Honeypot V-12. Until December 28, 2026: Volta 12X AmPLIfy.

Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4> ·
[the engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) ·
[every figure](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md)

`scripts/deepseek.sh` makes the twelve-card pack from DeepSeek’s own checkpoint; with `PICTURES=1` before it the server reads pictures too. The [four- and eight-card packs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/deepseek/README.md) keep the routed experts in host memory: [V-8 FP](#v-8-fp) below; the one for four cards is still being made faster. The measurements below were taken with version 5.1.

Since December 29, 2026 this build runs on our own [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine), in Rust and CUDA. DeepSeek-V4.1-Flash-1214 with all 15,360 routed experts in card memory as DeepSeek published them. MEASURED 2027-01-01 over HTTP: 185 W on eight cards and 200 W on four, memory clock 1,053 MHz on eight cards and stock 877.5 MHz on four, greedy, thinking off, prompts the server has never seen, 1,024 tokens out, medians.

| What | Figures |
|---|---|
| **Hardware** | 12x V100-SXM2-32GB on three NVLink boards; three pipeline stages of four tensor-parallel cards (layers 0-13, 14-28, 29-39) |
| **Speed, one request** | Code / prose after 1K, 445 / 208 tok/s. After 8K, 467 / 226. After 32K, 421 / 227. After 128K, 373 / 222. After 256K, 399 / 215. It reads at 16,474 tok/s at 128K (first token after 8.0 s) and 16,336 at 256K (16.0 s) |
| **A follow-up in a long chat** | On a chat of 131,072 tokens the first token comes after 0.33 s for 1,024 new tokens and 0.70 s for 4,096 |
| **Several requests together** | At 128K per request, two, three and four chats write 719, 967 and 967 tok/s for code and 448, 608 and 609 for prose. Eight at 1K write 1,234 for code and 900 for prose |
| **A long read beside chats that write** | 128,000 tokens take 10.0 s with one writer, 11.9 s with two and 13.0 s with three. The longest pause was 56 ms |
| **Context and KV cache** | The [script](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/scripts/deepseek.sh) starts with eight chats of up to 524,288 tokens each. In [one run](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md#one-very-long-chat) it read 478,156 tokens in 33.3 s and found all five hidden lines. The next turn of 85 tokens began after 0.13 s. It keeps chats on the cards only, with no store in memory or on disk |
| **Accuracy** | HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 % and MATH-500 97.0 % (485 of 500). MEASURED 2026-12-29 on the engine at commit [`ae1e1894`](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/commit/ae1e1894e4ffc50b2c3c9dfc3618b1f54b01f740): thinking on, temperature 0, eight at a time; GSM8K is all 1,319 questions, 8-shot, strict match. On one short prompt we also checked all forty layers against DeepSeek's own code |
| **Can you start it?** | Yes: `git clone` of the engine and one script bring the engine, 510 GB of DeepSeek's own weights, the packing and the start. Check the [driver, toolkit, memory and disk requirements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it) before starting |

### The package on 1Cat-vLLM

This is the build as released on December 28, 2026, on 1CatAI's engine. It stays, complete, in [the same repository](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/tree/17f5e027f460a7cef1cd5724d9f847789846ed95#the-package-on-1cat-vllm). What was changed in it and what each change gave: [its optimizations](optimizations/volta-12x-amplify.md).

DeepSeek-V4.1-Flash-1214 with every routed expert in NVFP4, all 15,360 in card memory. MEASURED 2026-12-28: 185 W on eight cards and 200 W on four, no clock ceiling, memory clock 1,053 MHz on the second and third stage's eight cards and stock 877.5 MHz on the first stage's four,
greedy, thinking off, prompts read cold, 1,024 tokens out, **medians: one to four chats up to 128K ran three times, the other cases twice**.

![Writing and reading speed of one request by prompt length, code and prose, on the package on 1Cat-vLLM](https://raw.githubusercontent.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/main/docs/img/speed-1214-light.svg)

![Reading and writing speed of one chat by prompt length, before and after the release of 2026-12-28](https://raw.githubusercontent.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/main/docs/img/speed-1214-change-light.svg)

![What one to four chats write together at 128K tokens each, before and after the release of 2026-12-28](https://raw.githubusercontent.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/main/docs/img/speed-1214-chats-light.svg)

*All three charts show the package on 1Cat-vLLM.*

| What | Figures |
|---|---|
| **Hardware** | 12x V100-SXM2-32GB on three NVLink boards; three pipeline stages of four tensor-parallel cards (layers 0-13, 14-27, 28-39) |
| **Speed, one request** | Code / prose after 1K, 326.1 / 178.3 tok/s. After 32K, 341.2 / 173.4. After 128K, 340.2 / 191.4. After 256K, 305.6 / 183.3. Code reads at 14,577 tok/s at 128K (9.0 s) and 14,483 at 256K (18.1 s). |
| **A follow-up in a long chat** | On chats starting at 131,072 tokens, median first token after 0.40 s for 1,024 new tokens and 0.76 s for 4,096. |
| **Several requests together** | At 32K per request, two, three and four chats wrote 618, 770 and 618 tok/s for code and 324, 404 and 266 for prose. Eight at 1K wrote 457 for code and 251 for prose. |
| **A long read beside chats that write** | At 128,000 tokens the read took 13.46–13.57 s with one writer, 15.87–15.99 s with two and 19.82–20.07 s with three. The worst pause was 152 ms with slicing; without it, measured on December 27, 923 ms. |
| **Context and KV cache** | 524,288 tokens per request, eight slots. Eight chats of 524,272 tokens each fit at once: the fullest card used 30,651 of the 31,998 MiB we allow it. |
| **Accuracy** | It repeats its own seven long reference answers token for token. No benchmark set for answer quality has been run on this package with 1214 (the scores above are the engine's): **quality not established** |
| **Can you start it?** | Yes, since 2026-12-25: the repository holds the whole engine, every kernel's source, the converters and the scripts, and `scripts/install.sh` does the rest ([RUNNING.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/RUNNING.md)) |

**Before December** this build served 1017 (first release 2026-11-18). Its November figures, benchmark scores (92.7 on
HumanEval+, 97.0 on MATH-500, 86.4 on MMLU-Pro) and release history are in its
[legacy page](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md).

<a id="volta-8x-amplify"></a>

## V100 Megaspeed Honeypot V-8 FP: DeepSeek V4.1 Flash on eight cards and host memory

<a id="v-8-fp"></a>
Short: DeepSeek Megaspeed Honeypot V-8 FP. FP: every routed expert in full, at DeepSeek's own 4 bits.

Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4> ·
[the engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine)

DeepSeek-V4.1-Flash-1214 on two boards and our own engine, version 5.1. Host memory holds all 15,360 routed experts; the cards keep the 12,512 that are asked for most, and the processor computes some of the others itself.
MEASURED 2027-01-01 over HTTP: 185 W a card, memory clock 1,053 MHz on four cards and stock 877 MHz on four, PCIe 3.0 x8 a card, the n-gram tables in memory, temperature 0, thinking off, prompts the server has never seen, 1,024 tokens out, medians of two laps.

| What | Figures |
|---|---|
| **Hardware** | 8x V100-SXM2-32GB on two NVLink boards; two pipeline stages of four tensor-parallel cards (layers 0-19, 20-39). 501 GB of memory. With the n-gram tables read from an NVMe (`ENGRAM=drive`) 305 GB are enough. The answers stay the same and come more slowly: from one drive it read a 128K prompt at 1,214 tok/s (2026-12-30) |
| **Speed, one request** | Code / prose after 1K, 360 / 201 tok/s. After 8K, 360 / 213. After 32K, 350 / 207. After 128K, 327 / 202. After 256K, 338 / 196. It reads at 8,734 tok/s at 32K (first token after 3.75 s), 8,854 at 128K (14.8 s) and 8,565 at 256K (30.6 s) |
| **A follow-up in a long chat** | On a chat of 131,072 tokens the first token comes after 0.41 s for 1,024 new tokens and 0.84 s for 4,096 |
| **Several requests together** | At 8K per request, two chats write 600 tok/s for code and 325 for prose, three 717 and 362. At 32K, two write 318 for prose and three 349 |
| **Context and KV cache** | Three chats of up to 524,288 tokens each by default |
| **Accuracy** | HumanEval 98.8 % and HumanEval+ 93.3 %, thinking on, temperature 0, version 5.1, 2027-01-01 (version 4.1: 98.2 % and 93.3 %). How else its answers were checked stands on its [front page](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4#quality) |
| **Can you start it?** | Yes: `git clone` and `./run.sh` with the numbers of the eight cards bring the engine, 510 GB of DeepSeek's own weights, the packing and the start. What was tried of it and what was not stands on its [front page](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4#run-it) |

## V100 Megaspeed Honeypot V-8: DeepSeek V4.1 Flash on eight cards

Short: DeepSeek Megaspeed Honeypot V-8. Until December 28, 2026: Volta 8X AmPLIfy.

Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4> ·
[what worked, and what did not](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md)

DeepSeek-V4.1-Flash-1214 on eight cards with all 15,360 routed experts on the cards: 7,449 in the model's own 4-bit
form, the others in EXL3 at 2.4 bits a weight on average, most of them encoded by us. Release of 2026-12-26, measured that
day: 230 W per card on the first stage's four, 185 W on the other four, no clock ceiling, memory clock 1,053 MHz on all eight, public
text, greedy. Lengths are rounded.

![Seconds to the first token by prompt length, and writing speed](https://raw.githubusercontent.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/main/docs/img/speed-light.svg)

| What | Figures |
|---|---|
| **Hardware** | 8x V100-SXM2-32GB on two NVLink boards; two pipeline stages of four tensor-parallel cards (layers 0-19, 20-39) |
| **Speed, one request** | Writing, the mean of prose, law, code and reasoning: 239 tok/s after 1,024 tokens, 245 after 128,000, 230 after 252,000. After 128,000 tokens by kind: prose 183, law 212, reasoning 266, code 319. In a chat of 128,000 tokens the first token comes 0.33 s after 900 new ones, 0.73 s after 4,200 |
| **Reading a prompt cold** | 128,000 tokens in 11.2 s (11,457 tok/s), 13.4 s beside other long chats; beside such chats 252,000 in 24.2 to 26.9 s and 420,000 in 46.8 s |
| **Several requests together** | Four prompts of 128,000: all read after 55 s, then 340 tok/s in sum on law. On code, measured on December 29: two write 595 tok/s together, three 598, four 601 |
| **Context and KV cache** | 524,288 tokens per request, four slots, all four filled at once in test; the fullest card then held 32,263 MiB |
| **Accuracy** | The same next token as the full model at 95.2 % of the positions, the mean of six kinds of public text (142,214 positions; the full model with itself: 98.5 % on five texts). No benchmark set has been run |
| **Can you start it?** | One script installs it with the [model files on Hugging Face](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4). What we tried of it, and how long a start takes, stands in its [RUNNING.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/RUNNING.md) |

The first release, of 2026-12-21, had every expert at 2.8 bits, from [Avifenesh's pack](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw).
Its [figures](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/measurements-2026-12-21.md) and [its optimizations](optimizations/volta-8x-amplify.md) are kept.

<a id="volta-4x-amplify"></a>

## V100 Megaspeed Honeypot V-4: DeepSeek V4.1 Flash on four cards

Short: DeepSeek Megaspeed Honeypot V-4. Until December 28, 2026: Volta 4X AmPLIfy.

Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4> ·
[how it works](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/design.md) ·
[what was tried and did not make it](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/tried.md)

DeepSeek-V4.1-Flash-1214 on one board of four cards. All 15,360 routed experts lie in host memory in DeepSeek's own 4-bit form, two fifths of them on the cards as well; that part follows the chat, and the processor computes what a round of
writing misses. MEASURED 2026-12-26: 200 W a card, memory clock 1,053 MHz, a 12-core Threadripper PRO 3945WX with eight channels of memory, public text, greedy, prompts read cold, one run a cell.

![Tokens a second of one chat: writing by kind of text, writing and reading by length of the prompt](https://raw.githubusercontent.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/main/docs/img/speed-light.svg)

| What | Figures |
|---|---|
| **Hardware** | 4x V100-SXM2-32GB on one NVLink board, one stage of four tensor-parallel cards; 308 GiB of host memory at least |
| **Speed, one request** | Writing, short prompts, medians: code 133 tok/s, reasoning 133, law 118, prose 114. After 128K tokens: code 108, prose 107, law 101 |
| **Reading a prompt cold** | 128K tokens in 19.1 to 19.5 s (6,804 tok/s), 256K in 37.5 to 38.1 s |
| **A follow-up in a long chat** | On a chat of 128K: first token after 0.33 s for 20 new tokens, 1.24 s for 900, 1.83 s for 4,000 |
| **Several requests together** | They share the speed of one: three chats of 8K tokens that write code, 108 tok/s all together |
| **Context and KV cache** | 524,288 tokens per request, three slots; three chats of 522,900 tokens each were read together in 279 s, and each found the three lines hidden in it |
| **Accuracy** | The same first choice for the next token as DeepSeek's exact experts and dense matrices at 96.3 % of 22,098 places in 38 texts, KL 0.016. No benchmark set has been run |
| **Can you start it?** | Yes: `git clone` and `scripts/install.sh` bring the compiler, the engine, the converted model (421 GB) and the start; with `--convert` the script makes the same files from the original checkpoint, 429 GB more. It needs about 455 GB on an SSD. What was tried of it and what was not stands on its [front page](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4#run-it) |

## Volta Max uPLIft

This was an unoptimized build for the October model, 1017. The measurements remain in the original repository.

[![Volta Max uPLIft, a build for an October model on eight V100s, superseded by V-8 FP](https://raw.githubusercontent.com/ProprietaryLegal/ProprietaryLegal/main/assets/max-uplift.png)](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e)

Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e> ·
[Hugging Face package, 556 GB](https://huggingface.co/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4) ·
[its optimizations](optimizations/volta-max-uplift.md)

As much of the routed work at NVIDIA's NVFP4 precision as fits on eight cards, every routed expert on the cards.
MEASURED 2026-11-13 (close-out bench, two-slot default, cards at the default 300 W limit, clock ceiling 1,530 MHz)
unless the row gives another date.

| What | Figures |
|---|---|
| **Hardware** | 8x V100-SXM2-32GB on two NVLink boards; two pipeline stages of four tensor-parallel cards |
| **Context and KV cache** | 524,288 tokens per request. A follow-up after a changed reply resumes from a snapshot |
| **Concurrency** | Two slots by default, one and three as options. Every request gave the same token ids as the same prompt alone |
| **Can you start it?** | No. Superseded in December 2026 by DeepSeek Megaspeed Honeypot V-8 FP, which took over its repository, and kept there as a record on the [branch volta-max-uplift-1017](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/volta-max-uplift-1017); it needs the Volta sPLIt engine, whose repository alone does not make a running server |
| **Accuracy** | First release (one slot, native prompt reading), 2026-11-11, rules fixed before any capture: the same next token as NVIDIA's NVFP4 pack on 95.1 % of compared tokens; KL divergence from it 0.079 nats; 83.6 % on 513 MMLU questions. The default since 2026-11-12 (two slots, fast prompt reading): **quality not established** |

## Volta sPLIt

This was an unoptimized build for the October model, 1017. The measurements remain in the original repository.

[![Volta sPLIt, a build for an October model on eight V100s, superseded by V-8](https://raw.githubusercontent.com/ProprietaryLegal/ProprietaryLegal/main/assets/split.png)](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017)

Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017> ·
[Hugging Face card](https://huggingface.co/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-GGUF) ·
[its optimizations](optimizations/volta-split.md)

The 1Cat-vLLM DeepSeek-V4.1 package ([#1277](https://github.com/1CatAI/1CatRT/pull/1277), yangzhuxinyzx) ported to
two boards, with ISTA-DASLab's 2-bit GGUF and every expert resident on the cards. MEASURED 2026-11-05 (checkpoint
build, one request at a time, thinking off, greedy, 150 W per card, clock ceiling 1,522 MHz).

| What | Figures |
|---|---|
| **Hardware** | 8x V100-SXM2-32GB on two NVLink boards; two pipeline stages of four tensor-parallel cards with the Engram tables in host RAM |
| **Context and KV cache** | 524,288 tokens per request; KV pool 2,076,870 tokens. Needles found at about 450K and 498K tokens: 6 of 6 in 4 of 4 runs |
| **Concurrency** | One request at a time. Three chat slots (since 2026-11-11) keep three chats' caches |
| **Can you start it?** | No. Superseded in December 2026 by DeepSeek Megaspeed Honeypot V-8 and kept as a record on the [branch volta-split-1017](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017) of that repository |
| **Accuracy** | LegalBench 0.716 balanced accuracy (22 tasks); MMLU-Pro 79.9 % (700 items); HumanEval+ 89.6 %. The same next token as the original model 89.0 % of the time on a general panel, 92.5 % on a legal panel |

## Volta Full NVFP4

This was an unoptimized build for the October model, 1017. The measurements remain in the original repository.

[![Volta Full NVFP4, a build for an October model on eight V100s, superseded by V-8](https://raw.githubusercontent.com/ProprietaryLegal/ProprietaryLegal/main/assets/full-nvfp4.png)](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100)

Repository: <https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100> ·
[Hugging Face card](https://huggingface.co/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) ·
[its optimizations](optimizations/volta-full-nvfp4.md)

Every routed expert at exactly NVIDIA's NVFP4 precision on eight cards; the experts that do not fit are read from
pinned host RAM over PCIe. Built as an all-NVFP4 output to check other work against. MEASURED 2026-11-09, clock
ceiling 1,522 MHz.

| What | Figures |
|---|---|
| **Hardware** | 8x V100-SXM2-32GB on two NVLink boards; two pipeline stages of four; about 101 GB of experts in host RAM (ESTIMATE) |
| **Context and KV cache** | 524,288 tokens per request; KV pool 2,076,870 tokens. A 498,099-token prompt fit in memory |
| **Concurrency** | One request at a time |
| **Can you start it?** | No. Superseded in December 2026 by DeepSeek Megaspeed Honeypot V-8 and kept as a record; its repository alone does not make a running server |
| **Accuracy** | 44,696,862,720 folded expert values checked bit-equal to the NVFP4 formula. 83.8 % on 513 MMLU questions (2026-11-11) |

## Smaller and earlier V100 builds

| Repository | What it is |
|---|---|
| [deepseek-v4-flash-v100](https://github.com/ProprietaryLegal/deepseek-v4-flash-v100) | DeepSeek-V4-Flash on eight V100s with llama.cpp (July 2026): 12.2 tok/s generation, 209 tok/s prefill at 8K (MEASURED, 245 W per card); the root cause and fix of a silent quantized-KV corruption; and the interim DeepSeek-V4.1 results of 2026-11-01 on the EXL3 engine |
| [Volta sPLIt, `previous-build/`](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017/previous-build) | The first DeepSeek-V4.1 build on eight cards, on Phil Tompkins' EXL3 engine (2026-11-01): 42 to 46 tok/s decode by its own method |
| [deepseek-v4.1-v100](https://github.com/ProprietaryLegal/deepseek-v4.1-v100) | A fork of [philbert440's engine snapshot](https://github.com/philbert440/deepseek-v4.1-v100). Phil Tompkins' work |
| GLM-5.3-Flash NVFP4 on eight V100s with 1Cat-vLLM (September 2026; no repository of its own) | The first fast large-model build on these boards: about 49 tok/s without a drafter, 78.8 to 113.8 tok/s with the DFlash2 drafter on short prompts, 204,800 tokens of context (MEASURED; [earlier builds](optimizations/earlier-builds.md#glm-53-flash-nvfp4-on-eight-v100s-with-1cat-vllm-september-2026)) |
| **[swift-1.5-v100](https://github.com/ProprietaryLegal/swift-1.5-v100)** (start here with one board) | Swift 1.5 (a 27B model) on four V100s with the stock 1Cat-vLLM wheel: 247.7 tok/s decode at a 12K prompt, 203.5 at 96K, where the first token takes 41.6 s (MEASURED, 180 W, 1,477 MHz) |
| [Volta-8X-AmPLIfy-first-release](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-first-release) | The eight-card DeepSeek build of 2026-12-21 as first released, archived. Superseded by DeepSeek Megaspeed Honeypot V-8 |
| Hugging Face [DeepSeek-V4-Flash-V100](https://huggingface.co/ProprietaryLegal/DeepSeek-V4-Flash-V100), [1cat-vllm-sm70-fork](https://huggingface.co/ProprietaryLegal/1cat-vllm-sm70-fork) | The llama.cpp recipe of July 2026, and the engine source of September 2026; both superseded |
| [pli-labs, `research/v100`](https://github.com/ProprietaryLegal/pli-labs/tree/main/research/v100) | The V100 research notes of June and July 2026 |
| Hugging Face [deepseek-v4.1-flash-sm70](https://huggingface.co/ProprietaryLegal/deepseek-v4.1-flash-sm70), [sm70-fp8-block32-kernels](https://huggingface.co/ProprietaryLegal/sm70-fp8-block32-kernels) | The first twelve-card port ([1Cat-vLLM #1031](https://github.com/1CatAI/1CatRT/pull/1031), October 2026; UPSTREAM in the pull request: 2.8 to 3.9 tok/s without CUDA graphs) and its FP8 dense kernels ([#1021](https://github.com/1CatAI/1CatRT/pull/1021)) |

What each of these found: [optimizations/earlier-builds.md](optimizations/earlier-builds.md).

## Mirrors we keep (other people's work)

| Mirror | Original | Licence |
|---|---|---|
| [ProprietaryLegal/1Cat-vLLM](https://github.com/ProprietaryLegal/1Cat-vLLM) | [1CatAI/1Cat-vLLM, v1.6.1](https://github.com/1CatAI/1CatRT/tree/release/v1.6) (the project is now called 1CatRT), the Volta and Turing vLLM fork that our DeepSeek builds on eight and four cards and the twelve-card package use | Apache-2.0 |
| [ProprietaryLegal/v100-skinny](https://github.com/ProprietaryLegal/v100-skinny) | [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny), Dennis Vertzyas' hand-written NVFP4 and FP8 kernels for Volta | MIT (kernels, docs), Apache-2.0 (fork patches) |

## Sister work (not Volta)

[DGX Megaspeed Honeypot](https://github.com/ProprietaryLegal/DGX-MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2)
serves DeepSeek-V4.1-Flash-1214 on two NVIDIA DGX Sparks, a different chip (GB10).
Before it, retired on November 5, 2026, [DGX sPLIce](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload)
ran 1017 on two Sparks with an x86 machine that held the Engram tables and ran the drafter; its measurement harness is
[dsv41-window-harness](https://github.com/ProprietaryLegal/dsv41-window-harness).

## The hardware and the skill

What to buy to build one of these boards: [hardware.md](hardware.md). The method that produced the builds, packaged
for coding agents: [PLI Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder)
([front page, part 9](index.md#part-9-the-builder-skill)).
