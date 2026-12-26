# Volta 12X AmPLIfy and the pause in the middle of an answer

Nick Mermiges, Esq., PLI Labs · December 26, 2026

An answer is coming across your screen. Somebody else hands the server a long file. How long do you have to sit there before the next word appears?

We put that question to Volta 12X AmPLIfy, our build of DeepSeek V4.1 Flash 1214 on twelve Tesla V100 cards. With one chat writing prose, the longest pause we saw was 1.08 seconds. After we changed the way the server reads, it was 0.12 seconds. And the other person got an answer sooner, too.

## Who gets the next turn?

The cards come four to a board. Each board runs a section of the model. Between them they hold all 15,360 experts, the small networks DeepSeek calls on as it writes. We kept the exact four-bit values in the published NVFP4 pack. A request visits all three boards in order.

The server can keep eight conversations ready. But a board that is busy reading a long document can keep another conversation waiting. We cut a long read into pieces of about 30 milliseconds. Between pieces we let every writer take a turn.

On December 24 we sent a prompt of 128,000 tokens while the server was writing. A token is a piece of text, often part of a word. We ran the test four times on the same running server, with the change on, off, off and on. We averaged the two runs in each state and took the worst pause in each pair. The answers were identical in all four runs.

With one writer, the read took 22.5 seconds before the change and 15.8 after. The writer went from 48 to 63 tokens a second. There was a price. When we sent two to four equal prompts at the same instant, the median finish time was 1.2 to 1.5 percent later. One group of four took 7 percent longer. We kept the change.

## What one person sees

In the [December 24 speed tests](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4/blob/main/docs/speed-1214.md), a single new prompt of 131,072 tokens took 13.5 seconds to get an answer started. Once it started, we saw 286.8 tokens a second on code and 154.9 on prose.

We limited each card to 185 watts. Memory ran at 1,053 MHz on eight cards and 877.5 MHz on four. We ran each case once, with nothing saved from the prompt, thinking off and 1,024 tokens out, taking the most likely token each time. The published build includes three subsequent fixes with the same settings.

Even a greeting can go wrong. Without a system prompt, 17 of 36 short greetings produced stray tags or line breaks. We have no benchmark score for the quality of this model’s answers.

## Running it

Start with [the repository and installation steps](https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4#run-it). On Ubuntu 24.04, clone the repository, install the listed packages and run `scripts/install.sh`. You need three NVLink boards of four 32 GB V100 SXM2 cards, twelve processor cores, 152 GiB of memory and about 450 GB of disk plus room for saved chats. The installer builds the engine, fetches the converted model, checks the files and tests the server.

[All build notes](index.md)
