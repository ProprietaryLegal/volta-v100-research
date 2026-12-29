# DeepSeek Megaspeed Honeypot V-4 and the work we left to the processor

Nick Mermiges, Esq., PLI Labs · December 26, 2026

A board of four 32 GB Tesla V100 cards has 128 GiB of memory. The experts in DeepSeek V4.1 Flash 1214 alone take 260 GiB. We wanted all 15,360 of them, at the four-bit values DeepSeek published, on a machine with one board.

So we kept the experts in the computer’s memory. That left us a question we could put a clock on. When the cards need an expert they don’t have, is it quicker to bring it over or to have the processor do the work where it sits?

## What has to move

An expert is a small network the model consults as it reads or writes. One takes 18.2 MB. We measured 26.5 GB a second across the links to our four cards. At that rate moving one expert takes 0.69 milliseconds. We measured 0.25 milliseconds for the processor to do the work for one row, including 0.23 just to read the expert.

When the model writes, a missing expert usually has only a row or two to work on. We let the processor do it and send the result back. When the model reads a long prompt, hundreds of rows can use the same expert. Then it pays to move it to the cards.

About two fifths of the experts fit on the cards alongside everything else. Which ones? We [played out both choices](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/design.md) over 518,284 rows of public text. With room for 40 percent and six rows to a round, a fixed selection missed 274 experts a round. A selection that followed the conversation missed 88. We use the latter. You can see the cost when the subject changes. The next few rounds slow down while the cards catch up.

## A long file and a short question

On December 26 we measured our server with nothing else running, a twelve-core Threadripper PRO 3945WX, eight channels of memory and four cards limited to 200 watts each. Card memory ran at 1,053 MHz. For one chat we turned thinking off and chose the most likely token, a piece of a word, at each step.

On short prompts the median writing rate was 118.3 tokens a second across 17 legal prompts and 132.6 across six code prompts. On a fresh 128K-token prompt the answer began after 19.1 to 19.5 seconds, one run each on code, prose and legal text. A follow-up of 20 tokens in a chat that long took 0.33 seconds to start.

Three chats can stay open. They take turns. When we sent three 32K prompts together we saw a pause of 10.1 seconds in an answer. A fourth chat has to wait for a place.

## Running it

The [build and measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4) include the Ubuntu 24.04 commands. Clone the repository, install the packages it lists and run `scripts/install.sh`. You need one NVLink board of four 32 GB V100 SXM2 cards, at least eight processor cores with AVX2, 308 GiB of fast memory and about 455 GB on an SSD; to convert the original checkpoint yourself takes 429 GB more. The speed of that memory matters every time the processor has to read an expert.

[All build notes](index.md)
