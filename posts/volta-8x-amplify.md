# DeepSeek Megaspeed Honeypot V-8 and the cost of making an expert smaller

Nick Mermiges, Esq., PLI Labs · December 26, 2026

If we have room to keep one more piece of a model at full precision, which piece gets the space?

We had to answer that question to put all the experts in DeepSeek V4.1 Flash 1214 on eight 32 GB Tesla V100 cards. The model has 15,360 of these small networks. It calls on different ones as the subject changes. Even at four bits per weight, the form DeepSeek published, they won’t all fit.

## What gets the space

We counted how often the model used each expert on public text and how much it contributed. Then we measured the error we introduced by making that expert smaller. Legal text counted most in our decision. We wanted the space to go where the extra precision did the most good.

Consider just the choice between two and three bits. In a [test of ten experts](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/quantization.md), the two-bit version had 3.9 times the squared error of the three-bit version. At four bits the error fell to a quarter of the three-bit figure. Making everything equally small would have spent the same amount of space on each weight regardless of what we lost.

We kept 7,449 experts exactly as published. The other 7,911 average 2.4 bits per weight in a format called EXL3. We made 7,204 of those encodings ourselves, using 213 public documents. The other 707 came from Avifenesh. At the same widths, on text we had held out, our encodings had about 30 percent less squared error than Avifenesh’s.

Then we asked what difference it made to the next token, the piece of text a model chooses at each step. Over six kinds of public text, giving each kind equal weight, our build and the full four-bit model picked the same token 95.2 percent of the time. The figure was 95.9 percent on legal questions and answers and 92.2 on code. That tells us how closely we followed the model. It cannot tell us whether the legal answer was right.

## What the wait depends on

On December 26 we timed the server over HTTP with four cards limited to 230 watts each and four to 185. Memory ran at 1,053 MHz. The figures are means and prompt lengths are rounded.

With a fresh prompt of 128,000 tokens we waited 11.2 seconds for the answer to begin. The second board had room to help the other read all 19 eligible layers. With room for only six, the wait rose to 13.4 seconds. Adding 900 tokens to a conversation of that length took 0.33 seconds to get an answer started.

One chat at that length wrote 212 tokens a second on legal text, 183 on prose and 319 on code, always choosing the most likely token. We can keep four chats in memory. Editing an earlier question makes the server read the whole conversation again. It handles text only.

## Running it

Follow the [Ubuntu 24.04 instructions](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4#run-it) for the custom engine. You need two NVLink boards of four 32 GB V100 SXM2 cards, 64 GiB of memory and about 382 GB of NVMe space. Clone the repository, install the packages it lists and run `scripts/install.sh`. It builds the engine, downloads the [model files](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4), starts the server and tests it.

[All build notes](index.md)
