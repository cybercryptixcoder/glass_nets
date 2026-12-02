# SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference

- **Key:** arxiv-2612.02036
- **Authors / organisation:** Lijie Yang, Tri Dao, Ravi Netravali (Princeton University); Rajarshi Saha, Muhammed Fatih Balın (Amazon Annapurna Labs)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02036
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The key-value cache is re-read at every decode step and grows with every generated token, so in long-context and agentic serving it sets both the speed of decoding and how many requests fit on a card. Shrinking it is only worth doing if three things hold together: the outputs stay close to the uncompressed model, the memory actually falls, and the whole thing gets faster. The authors' claim is that the published methods each give up one of the three — eviction throws away tokens a later query needs, scalar formats lose too much at low bit widths, and some rotation or vector-quantization schemes either need a calibration pass per checkpoint or save bytes without a measured serving win. Their target is therefore a compressor that needs no calibration data, keeps quality at two and three bits, and ships with a kernel that makes the saving show up as throughput. The larger goal is a serving-stack change rather than an interpretability result, but the paper's object — the vector a trained attention head actually reads at every step — is squarely our subject.

## What they studied

The KV cache of Qwen3-4B, -8B, -14B and Qwen3-Coder-30B-A3B, plus GPT-OSS-20B and -120B as a second family and a scale check. The unit of analysis is a single key or value vector of one (layer, head, token), more precisely a whole block of consecutive tokens' vectors of one head, quantized jointly. They also study the H100 and H200 kernels that decode those vectors inside attention, and the vLLM plugin that serves them.

## How they did it

The cache frame is split into three regions: a BF16 sink of the first positions, a BF16 recent window of the last W positions, and a sealed middle holding low-bit codes. A block of B tokens is sealed once, a fixed number of steps after it completes, so sealing never waits on the newest token and can be batched across all layers in one launch. Each block's tokens are rotated by a fixed Hadamard-times-signs matrix after RoPE, a per-channel block mean is subtracted, each row is scaled by its own residual standard deviation, and the scaled row is coded by a permutation trellis code (CPTC) whose bit window slides over the vector; a Viterbi search picks the bitstream. The trellis window is cut from sixteen to ten bits, which loses 0.14 effective bits on a Gaussian source but divides the search work by 64 and shrinks the codebook from 128 KiB to 2 KiB, so it lives on chip; a warp encodes one 128-value row. Because each stored token reconstructs as a scale times a table lookup plus the block mean, the reconstruction is linear in the stored data and is fused into the attention contractions — the keys' mean folded into the scale's multiply-add once per block, the values' mean added as one rank-1 update per block weighted by the attention mass the online softmax already accumulates — so no dequantized cache is ever written to memory. They compare against BF16, FP8, a naive INT4, NVFP4, SAW-INT4, KIVI, TurboQuant and OSCAR on reasoning, coding, retrieval, LongBench, RULER at 64K, WikiText-2 KL, SWE-bench and two agentic benchmark domains. Separately they add the block-mean subtraction to three rival quantizers at a quarter-bit premium to test whether the finding is theirs alone.

## What counts as an explanation here

There is no explanation of a unit's function. What the paper offers as the *reason* its scheme works is a small causal story about the data: neighbouring tokens share a per-channel offset that an orthogonal rotation redistributes but cannot delete, because rotation preserves the mean's norm, and since the trellis codebook is matched to a zero-mean Gaussian, precision spent on a common offset is precision not spent on the token-specific part. That story is made testable by an identity — per-channel root mean square equals standard deviation plus the offset's norm — and then by a controlled comparison of four ways of subtracting means. It is a partial mechanical account of why one preprocessing choice helps, not a model of what any attention head represents.

## How they judged success

Three families, kept apart. Quality: six-task mean accuracy (GPQA-Diamond, HumanEval, AIME-25, AIME-26, MATH-500, 32K needle retrieval) on three Qwen3 sizes; the five-task RULER mean at 64K; KL divergence from BF16 on WikiText-2 over 65,504 scored positions per arm; agentic pass rates on SWE-bench Verified and two tool-use domains with binomial uncertainty; GPT-OSS accuracy and KL on four settings. Storage: bits per value counting scales and mean metadata, and the implied memory reduction. Speed: attention-kernel speedup against BF16 FlashAttention-3 across context and batch under a fixed timing protocol, and end-to-end token throughput in vLLM at 16K, 32K and 64K with peak-over-batch reported beside equal-batch. Controls are the important part: an INT4 baseline with matched preprocessing for the component ablation; a rate-matched comparison for the additions that cost no extra bits; a paired per-chunk test for the mean variants; an oracle sequence-wide mean and a causal running mean as the two alternatives to their block mean; and a second machine for the timing sweep.

## What they found

At three and four bits the six-task mean stays within 0.7 points of BF16 at every size, at 3.41 bits per value; at two bits it loses 3.81, 2.35 and 0.37 points on the three Qwen3 sizes at 2.41 bits per value, a 6.6-fold memory reduction. On the 64K RULER mean of 86.5 the three settings land at 85.9, 85.5 and 85.6, while SAW-INT4 loses 2.2, OSCAR 13.3 and TurboQuant 10.9. WikiText-2 KL is 1.6 × 10^-3 at about 4.41 bits against 3.3 × 10^-3 for SAW-INT4 at 4.25 and 1.34 × 10^-2 for NVFP4 at 4.50, and 1.9 × 10^-2 at 2.41 bits against OSCAR's 3.8 × 10^-2 at the 3-bit level. On GPT-OSS-120B the four-bit model reaches 94.2 on AIME-25 and 83.0 on 32K retrieval against BF16's 95.0 and 83.9, where the unmodified four-bit baselines reach 70.0 to 73.3 and 48.2 to 61.1. Block means remove 71 percent of key energy and 26 percent of value energy in a 16-token block, against 48 and 9.5 for one sequence-wide mean, and cut KL by 23 percent at four bits and 43 percent at two bits even when the rival mean is given the whole sequence to look at; adding the same subtraction to three other quantizers improves all 30 model, quantizer and metric combinations. Peak decode throughput at 64K is 2.81 times BF16 for the four-bit setting and 3.44 for the two-bit one, against at most 1.38 for SAW-INT4, 2 for OSCAR and 0.24 for TurboQuant.

## Limits and open problems they name

The reconstruction is a shared-memory lookup per value, so once the cache is small enough the bytes stop being the bottleneck and the kernel is bound by instruction issue and load; further gains are capped and the authors say so. They note that hardware which decodes the trellis natively would remove that cap. Their own comparison shows TurboQuant as shipped in vLLM decoding slower than BF16, and they give a window in which it is not worth compressing at all: at batch one their attention speedup is below one from 4K to 32K context.

## What we take from it

- **Format — separate the three claims and price each in its own currency.** The paper never lets a quality number stand in for a memory claim or a speed claim: bits per value include the metadata, the memory ratio is computed from those bits, and throughput is measured end-to-end in the serving engine rather than inferred from bytes saved. For us: any compression of a readable state ships bits-including-metadata, the task metric at matched bits, and a measured latency, on the same rows.
- **Method — a shared component estimated once per block beats the same component estimated per unit, and the test is a matched alternative.** The measured offset is real and rotation cannot remove it; the paper's contribution is where it gets estimated, and it proves that by giving the rival estimators the same codec and even more information.
- **Measure — a linear readout can be folded into the consumer, and the fold is what makes the win.** Because reconstruction is a table lookup times a scale plus a mean, the mean enters the attention output as one rank-1 term per block. That is the general shape we want for any surrogate state we build: write the replacement so the quantity the network actually uses is linear in what we store, then the error we care about is the error after that fusion, not the reconstruction error.
- **Warning — the corpus for a difference statistic has to be the served one.** The gain here rests on a per-channel offset across tokens; measured on another model family the same trick still helps every baseline it touches, which is the evidence it is structure in these caches and not an artefact of one checkpoint's activations.
- **Warning — a lossless-looking mean hides per-input change.** Three of four 64K RULER tasks are level with BF16 while variable tracking falls 2.8 points and SQuAD QA 1.3; the mean is what is reported as "effectively lossless". We keep per-task and per-input breakdowns next to any aggregate.

## Tags

unit: layer
form: replacement-model
method: decomposition
eval: ablation | downstream-task | prediction/simulation
goal: control/editing | evaluation-of-methods
