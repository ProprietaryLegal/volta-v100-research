# DeepSeek Megaspeed Honeypot V-8: every optimization of the first release

**This page is the release of 2026-12-21.** The release of 2026-12-26 has other experts, new kernels and other figures; its own list is [docs/what-worked.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md).

Build: DeepSeek-V4.1-Flash-1214 on eight V100-SXM2-32GB, two pipeline stages of four tensor-parallel cards (layers 0 to
19, 20 to 39). All 15,360 routed experts are in card memory at 2.8 bits a weight.
Repository: <https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4>.

Sources: its [docs/what-worked.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md)
and [docs/measurements-2026-12-21.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/measurements-2026-12-21.md).
Nothing here was measured for this page. Figures of the present release: [../builds.md](../builds.md#volta-8x-amplify).

**What EXL3 asks of a V100.** EXL3 stores weights as paths through a trellis: a kernel must decode bits before it can
multiply. Volta has no hardware for that, so the format trades reading fewer bytes for more instructions per weight. The
experts here are Avifenesh's 2.8-bit pack; the kernels derive from Rivet Philbot's Volta implementation.

## Adopted

Each row was tested alone or in a small group: off, on, on, off, four separate boots, 2026-12-21, 185 W per card. The rows
start from different points, so do not add them. The bar is the larger of 1.8 % and the spread between like runs. No row
changes an answer: the build repeats the same seven long answers and scores byte for byte with its settings on or off (28
of 28).

| Change | What it is | Result |
|---|---|---|
| **Six-row kernel for writing** (`VLLM_V41_EXL3_DECODE`) | One token plus five drafts makes a step six rows. The kernel plans the routes beside the first transform, decodes four neighbouring weights from one read, and loads the next tile during the current multiply. Five launches a layer in place of six | 116.6 to 142.6 tok/s after 1,024 tokens (**+22.3 %**); 88.7 to 106.9 after a long chat's follow-up (+20.5 %) |
| **Grouped 64-row kernel for reading** (`VLLM_V41_EXL3_PREFILL`) | Rows that go to the same expert are grouped, and each decoded strip of weights is used for up to 64 rows | a follow-up's first token 0.950 to 0.877 s (-7.75 %, bar 6.78 %); a cold 131,072-token read 54.5 to 41.1 s, INCONCLUSIVE because the sensor log had gaps |
| **57 settings carried from the twelve-card 1214 engine** | attention, the sparse index, projections, gates, the Engram transfer, the stage hand-off, slot memory | writing +7.7 % after 1,024 tokens and +11.0 % after the follow-up; the cold read 41.3 to 30.3 s, observed only |
| **Threads pass a shared word instead of reading it twice; a CUTLASS multiply for the shared expert on full blocks** (tested together) | exact changes to the two kernels above | inside the bar: writing 1.5 % faster (bar 1.8 %), the cold read 2.5 % shorter (bar 4.5 %), follow-up 1.5 % longer (bar 1.8 %). Kept because they are exact and lose nothing measurable |

## Left out

| Tried | Why it is out |
|---|---|
| A lookup table for decoding the trellis | 1,722 microseconds against 240 for integer arithmetic on one layer |
| Three prompt chunks in flight for one request | It changes rounding: none of the seven answers stayed the same |
| Releasing cached card memory less often (at 8,192 rows, not 2,048) | It left a card 65 MiB under its limit. The same setting won on [the twelve-card build](volta-12x-amplify.md), which has the room |
| Three layers of full prompt blocks moved to the second board, which mostly waits during a read | Exact, but one pair ran 1.2 s faster and the other 1.5 s slower, for 3.8 GiB more on each second-stage card |
| Restoring a conversation from disk | After a restart the answer changed. A continuation from memory already differs from a cold read, so the test cannot say whether the disk is at fault |

## What carries over

- **Decode by arithmetic, not by table.** The lookup lost by seven times on a card whose cache is 6 MB.
- **Loading the next tile during the current multiply works without `cp.async`** ([the kernel guide](../method/kernel-building.md#step-3-what-sm_70-has-and-does-not-have)).
- **On power-limited cards the clock moves during a read**, so compare wall times from like starting temperatures, and
  check what your sensor log misses: the first script here had gaps of over 150 ms across up to 36 % of a read.
