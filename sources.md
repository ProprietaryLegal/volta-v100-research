# Sources

Every external source this repository relies on, with its link and what it is used for. Pull requests and issues
of 1Cat-vLLM are listed with their authors in [CREDITS.md](CREDITS.md) and are not repeated here. The research
notes under [research/](research/README.md) carry their own reference lists, the longest in
[the kernel survey](research/kernels/KERNEL-RESEARCH-REPORT.md).

## PLI Labs' own repositories and packages (the records behind the MEASURED figures)

| Source | Used for |
|---|---|
| [Muse Glimmer Megaspeed Honeypot V-1 to V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB), [measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB#measurements), [kernels](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/main/docs/kernels.md) and [every run](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/tree/main/docs/results) | Muse Glimmer timings on one, two and four cards, the changes to 1CatRT and their gains |
| [Qwen4 Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB), [measurements on our engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#speed), [of the package on 1CatRT](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB#measurements), [kernels](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/main/docs/kernels.md) and [every run](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/main/docs/results) | Qwen4 timings, the changes to 1CatRT and their gains |
| [Mistral 5 Nano Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4), [measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4#measurements), [kernels](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/blob/main/docs/kernels.md) and [every run](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/tree/main/docs/results) | NemoChonk timings, the changes to 1CatRT and their gains |
| [Inkling Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4), [tests and measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4#measurements), [development results](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/what-worked.md) and [model files](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) | Inkling timings, next-token checks, implementation and installation |
| [Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017): README, [docs/levers.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/levers.md), [docs/method.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/method.md), [docs/four-card.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/docs/four-card.md), [engine/production](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017/engine/production) | Every Volta sPLIt figure; the A/B method; the patches |
| [Volta sPLIt on Hugging Face](https://huggingface.co/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-GGUF) | The build's card |
| [Volta Max uPLIft](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e): README, [docs/measurements.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/docs/measurements.md), [docs/history.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/docs/history.md), [docs/acceptance](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e/docs/acceptance), [the closeness test's preregistration](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/quality/closeness-test/PREREGISTRATION.txt) | Every Volta Max uPLIft figure; the window method; the closeness judge |
| [Volta Max uPLIft package on Hugging Face](https://huggingface.co/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4) | The build as one download |
| [Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) | Every Volta Full NVFP4 figure; the exact fold; the cost of host-RAM experts |
| [deepseek-v4-flash-v100](https://github.com/ProprietaryLegal/deepseek-v4-flash-v100) | The July 2026 llama.cpp build; the quantized key-cache bug; the interim EXL3 results |
| [swift-1.5-v100](https://github.com/ProprietaryLegal/swift-1.5-v100) | A model that fits one board |
| [deepseek-v4.1-v100](https://github.com/ProprietaryLegal/deepseek-v4.1-v100) | Our fork of Phil Tompkins' engine snapshot |
| [pli-labs, research/v100](https://github.com/ProprietaryLegal/pli-labs/tree/main/research/v100) and its [July 2026 case study](https://github.com/ProprietaryLegal/pli-labs/blob/main/research/v100/serving-optimization-2026-07/README.md) | The earlier V100 notes |
| Hugging Face [deepseek-v4.1-flash-sm70](https://huggingface.co/ProprietaryLegal/deepseek-v4.1-flash-sm70), [sm70-fp8-block32-kernels](https://huggingface.co/ProprietaryLegal/sm70-fp8-block32-kernels) | The record of the first twelve-card port and its FP8 kernels |
| [DGX Megaspeed Honeypot](https://github.com/ProprietaryLegal/DGX-MegaSpeed-Honeypot-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2) | The build on two DGX Sparks |
| [DGX sPLIce](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload), [dsv41-window-harness](https://github.com/ProprietaryLegal/dsv41-window-harness) | The build on DGX Sparks before it, retired on November 5, 2026, and its fenced-window harness |
| [DeepSeek Megaspeed Honeypot V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4): README, [docs/what-worked.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/what-worked.md), [docs/measurements.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/measurements.md) | Every DeepSeek Megaspeed Honeypot V-8 figure |
| [DeepSeek Megaspeed Honeypot V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4): README, [docs/design.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/design.md), [docs/speed.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/speed.md), [docs/tried.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/blob/main/docs/tried.md) | Every DeepSeek Megaspeed Honeypot V-4 figure; what a missing expert costs on the processor and over PCIe |
| [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): README, [docs/deepseek-bench.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md) | Version 4.1 of the engine and the [DeepSeek packing guide](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/deepseek/README.md). The figures for twelve cards and for Muse Glimmer are from 2026-12-29, before version 4, those for eight cards and host memory from 2026-12-30. The [DeepSeek script](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/scripts/deepseek.sh) gives the chat limits |
| [DeepSeek Megaspeed Honeypot V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4): README, [docs/legacy-1017.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/main/docs/legacy-1017.md) (its 1017 page), [docs/measurements.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/main/docs/measurements.md), [docs/history.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/main/docs/history.md), [the time budget](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/main/research/TWELVE-CARD-TIME-BUDGET.md), [kit/](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/tree/main/kit) | Every earlier twelve-card figure; the three-stage engine change; where the time goes |

## Engines and kernels

| Source | Used for |
|---|---|
| [1CatAI/1Cat-vLLM, v1.6.1](https://github.com/1CatAI/1CatRT/tree/release/v1.6) (Apache-2.0; the project is now called 1CatRT) | The engine for our DeepSeek builds on eight and four cards and for the twelve-card package. Pull requests: [CREDITS.md](CREDITS.md) |
| [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) (MIT; fork patches Apache-2.0) | The NVFP4 and FP8 kernels for Volta; the measured read ceiling of 879 GB/s; kernel throughput by row count; the comparison with an RTX 5090 |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) (Apache-2.0) | The serving engine underneath; Model Runner V2 |
| [Infatoshi/kernelbench.com](https://github.com/Infatoshi/kernelbench.com) at `88f5d5b` (2026-12-23), by Elliot Arledge (MIT in the folders used) | How kernel tests fail to see wrong kernels; whole-step kernels. All its figures are UPSTREAM and from newer cards |
| [philbert440/deepseek-v4.1-v100](https://github.com/philbert440/deepseek-v4.1-v100) and the [EXL3 pack](https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100) | The engine and weights of our first eight-card build; the design reference for the prefill skip |
| [Elevatormusic/TensorFold #25](https://github.com/Elevatormusic/TensorFold/pull/25) | Coupled sampled drafts |
| [0rand/deepseek-v41-tensorfold-spark](https://github.com/0rand/deepseek-v41-tensorfold-spark) | The same idea in a DGX Spark recipe; expert top-p pruning (tested here, lost) |
| [sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41) | The two-Spark launcher. sudoingX also wrote the `p4_kld.py` fidelity method behind Volta sPLIt's next-token agreement figures |
| [Peuqui/triton](https://github.com/Peuqui/triton) | The Triton fork behind 1Cat's tensor-core prefill routes |
| [Leonccaa/ReVolta](https://github.com/Leonccaa/ReVolta) (Apache-2.0) | Another V100 inference server; reviewed for ideas during the twelve-card work |
| [mw00/project-maya](https://github.com/mw00/project-maya) (MIT), [lxe/dsx](https://github.com/lxe/dsx) (MIT) | Other engines for the same model family on consumer cards; read as research leads |
| An NVIDIA developer-forum thread on GLM-5.3-Flash NVFP4 on eight V100s, and a Reddit post by the 1Cat authors on two years of making P100 and V100 cards work (September 2026; not linked: we could not confirm the addresses) | Where the 1Cat-vLLM work started for us |
| [ggml](https://github.com/ggml-org/ggml); [llama.cpp issue #25382](https://github.com/ggml-org/llama.cpp/issues/25382) | The GGUF and IQ formats; the quantized key-cache bug report |

## Models and weights

| Source | Used for |
|---|---|
| [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) | The model, its drafter, config and tokenizer |
| [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [LibertAIDAI's NVFP4 pack](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4), [Avifenesh's EXL3 pack](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) (MIT) | The December builds' model and experts |
| [nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) (MIT) | The NVFP4 experts; NVIDIA's accuracy table (UPSTREAM) |
| [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (MIT) | The 2-bit experts of Volta sPLIt; the non-expert tensors and Engram tables of the 1017 builds |

## Vendor documents

| Source | Used for |
|---|---|
| NVIDIA, [Tesla V100 GPU architecture whitepaper](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf) | 80 SMs, 900 GB/s HBM2, about 125 TFLOPS FP16 tensor throughput, the 6 MB L2 cache |
| NVIDIA, [Volta tuning guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html) | What `sm_70` has: `mma.sync.m8n8k4`, shared memory and register limits |
| NVIDIA, [Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html), [Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and [Blackwell](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) tuning guides | What each later generation added |
| NVIDIA, [DGX Spark hardware overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) | 128 GB of unified memory at 273 GB/s |
| NVIDIA, [PTX instruction set](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) | Which instruction needs which generation (read 2026-12-23) |
| NVIDIA, [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) | What memcheck and racecheck can and cannot see |
| NVIDIA, [CUDA features archive](https://docs.nvidia.com/cuda/cuda-features-archive/index.html) | CUDA 13.0 removed offline compilation for Volta |
| PyTorch, [dropping Volta from the CUDA 12.8 binaries](https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290) | Which PyTorch builds still support `sm_70` |

## Writing about the hardware

| Source | Used for |
|---|---|
| The founder's public posts and comments on Reddit, February to November 2026: the board post of [2026-03-11](https://www.reddit.com/r/LocalLLaMA/comments/1rql2f3/4_32_gb_sxm_v100s_nvlinked_on_a_board_best_budget/), the hardware updates of [2026-11-05](https://www.reddit.com/r/homelab/comments/1xoumr9/lawyers_v100_homelab_update_two_4card_sxm2_nvlink/) and [2026-11-12](https://www.reddit.com/r/homelab/comments/1xusbar/lawyers_v100_homelab_update_2_the_8x_v100_box_now/), and the comments linked where they are quoted | Prices as paid, the power measurement, cooling, the hardware faults, the driver branch. Quoted in part 8 of the front page and in [hardware.md](hardware.md) |
| eBay listings of the parts and searches for them (linked in [hardware.md](hardware.md)) | What each part is called on the used market; the price ranges are what such parts sold for in 2026 |
| Tom's Hardware, 2026-11-09: [Lawyer builds private AI server with eight used Nvidia V100 GPUs](https://www.tomshardware.com/tech-industry/artificial-intelligence/lawyer-builds-private-ai-server-with-eight-used-nvidia-v100-gpus-up-to-215-tokens-per-second-to-keep-legal-files-offline-costing-about-usd2-400-per-four-gpu-board) | Independent coverage of the eight-card build |
| TechCrunch, 2025-02-21: [Sakana walks back claims that its AI can dramatically speed up model training](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/) | Why AI-written kernels need adversarial tests |

## The skill

[PLI Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder): the method of this repository packaged
for coding agents. Its optimization loop is borrowed, with credit, from the hill-climbing scripts at
<https://github.com/0xsero>.
