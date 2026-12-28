# Inkling 2 Small and the second question

Nick Mermiges, Esq., PLI Labs · December 26, 2026

“And what does this add?”

That was the question we sent after giving Inkling 2 Small a long stretch of Title 28 of the United States Code. We added another passage of the statute and asked the model to read it in light of what it had already seen.

In a law office, the second document may come in after somebody else has spent the afternoon using the same machine. If the server has to read the original file again, a short question can cost as much time as a new case.

We built a [text server for Inkling 2 Small](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) on twelve 32 GB Tesla V100s. Four cards work together on each part of the model. An answer goes through three such groups. The tricky part was deciding what the server could safely keep when a different conversation needed the space.

## Giving up a seat

We set aside 96 GiB of the computer’s memory for conversations. The server can move the calculations for a file off the cards. It can bring them back when we ask another question. A new chat gets to use the space on the cards in the meantime.

An early version made it through a full round of single questions. Then three chats tried to write at once and the server stopped. A piece of memory had changed hands. The new chat treated some of the previous chat’s numbers as instructions for how to read its own numbers. One of those values made the calculation undefined. We fixed the handoff by clearing that memory.

We also changed how the cards read the earlier text. In one part of the calculation, neighboring workers on the card kept trying to read the same bank of memory at once. We rearranged the data. On one rested V100 in the output group, that [attention calculation](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/what-worked.md) for 877 positions following 126,976 earlier ones fell from 13.05 to 10.34 milliseconds. That is one operation inside the model.

## What the person asking saw

Across three trials with a new 128,000-token prompt, the answer began after **11.56 seconds** on average. A token is often part of a word. When we added 877 tokens to a conversation of that size, the average wait was **0.279 seconds**. Adding 4,181 took **0.807 seconds**.

With two other chats writing, we waited 0.375 seconds for an 877-token follow-up while the conversation was on the cards. We gave all eight seats to other chats and tried another 877-token follow-up. The wait was 0.475 seconds, including the time to bring the conversation back. We ran that pair once.

For a single chat starting at 127,642 tokens, we measured 277 tokens a second writing legal text and 383 writing code. Those are means of two questions each at temperature zero, with up to 500 tokens per answer. The [full results](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4#measurements) give the clocks and power limits. We timed one machine. We checked the arithmetic behind the model’s choices, but we did not grade the legal answers.

We took those measurements before a [repair to the part that guesses the next few words](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/what-worked.md#a-reader-could-miss-a-layer). The server stopped 38 minutes into a load test. One part of the card could write over a result before another part had read it. We gave each layer its own space to write in.

## Running it

You need three NVLink groups of four V100s, at least 130 GiB of available host memory and about 400 GB of disk space. Check the [model files and download status](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4). Follow the [Linux setup and device order](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/RUNNING.md), clone the repository and run `scripts/install.sh`. The installer builds the engine and tests the server. Use `scripts/bench.sh` to time it and `scripts/stop.sh` when you finish.

[All build notes](index.md)
