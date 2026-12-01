# Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insight

- **Key:** arxiv-2509.24169
- **Authors / organisation:** Haolin Yang, Hakaze Cho, Kaize Ding, Naoya Inoue; Japan Advanced Institute of Science and Technology (JAIST) and Northwestern University
- **Date:** 2025-09-29 (v1); 2026-04-30 (v2, the build read)
- **Link:** https://arxiv.org/abs/2509.24169
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

In-context learning works, and an active hypothesis says demonstrations are summarised into a *task vector* (TV), a single vector added to a hidden state that recovers few-shot accuracy on a zero-shot prompt. Two things were missing. First, every TV in the literature is **extracted** — patched out of ICL hidden states, summed from selected head outputs, or optimised through layered pipelines — so the object under study is a by-product of the extraction recipe, not the best available vector. Second, and more importantly for this survey, nobody had said **how** an injected TV actually changes the computation that follows it: which components consume the vector, and what they do to it. The authors attack both, and the second is the reason to read the paper here.

## What they studied

Eight decoder-only models: Llama2-7B and 13B, Llama3-8B and 70B, Llama3.1-8B (the main-text model), Llama3.2-3B, Qwen2.5-32B and Yi-34B — sizes above 10B run in 4-bit. Seven datasets: Capital, Capitalize and Antonym (the TV-literature staples), SST-2, TREC, SNLI and RTE; plus the Myopic generation dataset from the steering literature. The unit of analysis is a **d-parameter vector injected at a chosen set of layers and token positions**, and secondarily the **attention head** (its OV circuit, its saliency score, its attention distribution) and the **linear transport matrix** from one layer to the last.

## How they did it

They train the TV directly: add a vector θ to the hidden states indexed by a layer set L and a position set P, then take gradients of the negative log-probability of the correct label for the zero-shot query with respect to θ alone. AdamW, learning rate 0.001, weight decay 0.01, up to 10 epochs, 100 samples per epoch, early stopping with patience 2. Models are frozen; only θ moves. That gives them the reference vector, and 35 separately trained middle-layer LTVs (7 tasks, 5 seeds each) to measure cross-task similarity.

For the mechanism they run three interventions. (1) **OV reconstruction.** Since a head's output to the last token is a weighted sum of OV-transformed residual states, an injected θ contributes `c·W_O^T W_V θ` at every later head; they sum that contribution over every head in every layer after injection, rescale the sum to θ's norm, inject it back at the original site, and see how much of the accuracy gain it reproduces. (2) **Saliency ablation.** Score every head after the injection layer by |output| times |∂p(correct)/∂output|, take the top 10 % as "key heads", ablate them (set the output to zero) and compare against ablating a random 10 %. (3) **Linear transport.** Fit a d×d matrix `W_TV,(l)` by ridge-compressed least squares that predicts the last-layer hidden-state change from the injected vector, then reconstruct a proxy TV from the rows of `W_U W_TV,(l)` and re-inject it. Crucially they perturb θ with isotropic Gaussian noise λ_i ε_i at fixed SNR (noise norm exactly half θ's norm) before fitting, because regressing on the clean θ alone yields a rank-1 solution that trivially reproduces θ and makes reconstruction meaningless. The fitted matrix is then split by polar decomposition into an orthogonal rotation `Q` and a PSD stretch `Σ`, and each half is applied separately to see which one does the work at which depth.

## What counts as an explanation here

A **two-level mechanistic account** with a linear replacement model at the top. Low level: an attribution of the effect to a component class (attention OV circuits) and to a ranked subset of individual heads, validated by ablation. High level: a **fitted linear operator** from the injection layer to the final layer, decomposed into rotation and stretch, which is offered as the channel through which the vector steers the answer. The paper is explicit that this is partial — the OV reconstruction does not recover the full gain, and the residual gap is attributed by argument (nonlinearities, and the reconstructed vector perturbing attention weights) rather than closed.

## How they judged success

Prediction accuracy versus four baselines on the same queries: zero-shot, 8-shot ICL, Vanilla TV, and Function Vector; plus State Vector and I2CL in the appendix. Mechanism claims are judged by (a) how much accuracy the OV-sum reconstruction recovers compared with the original TV, with an MLP-sum reconstruction as the contrasted alternative and a residual-only arm that omits the final-layer θ, (b) key-head ablation against random-head ablation of the same count, (c) whether the linearly reconstructed proxy TV matches the original at each depth, (d) a logit-lens accuracy / logit-difference / task-alignment triple tracked layer by layer, and (e) a Pearson test between reconstruction accuracy and the reconstructed vector's estimated logit discrepancy across all 32 layers. Cross-task claims use pairwise cosine similarity among 35 LTVs.

## What they found

LTVs beat both extracted baselines at every injection layer on Llama3.1-8B and usually match or exceed 8-shot ICL. At the traditional single middle-layer, last-position setting, the dataset average is **83.49 %** for LTV against **37.80 %** for Vanilla TV and **37.30 %** for FV. The gap is largest at depth, which the authors read as a challenge to the idea of a critical depth beyond which injected vectors cannot be used. On SST-2 the single vector, trained as a PEFT, reaches **92.89 %** at d parameters — against 85.67 % for prefix tuning at d and 91.63 % for rank-1 LoRA at 2d — with lower training latency and FLOPs (503.87 against 526.98 GB). Across the three non-Llama models at mid depth it lands between zero-shot and ICL: Llama3-70B 2.51 % ZS / 81.93 % ICL / **78.18 %** LTV; Qwen2.5-32B 12.52 / 85.44 / **75.59**; Yi-34B 14.82 / 81.33 / **81.37**.

The LTV is stable across seeds (intra-task cosine clusters, inter-task separates) and composes: the sum of an English→French and a Masculine→Feminine vector works on the composite English-Masculine→French-Feminine task, above both zero-shot and ICL. Cross-task transfer fails unless label spaces overlap — the SNLI LTV gives **46.21 %** on RTE and **0.00 %** on SST-2 and TREC, and the Capital LTV transfers to nothing — so the vector's orientation is governed by the label unembeddings it must move logits along.

Mechanically, OV reconstruction recovers much of the gain and MLP reconstruction far less, with no additional gain from combining them; key-head ablation hurts far more than random ablation. The transport matrix is largely linear: the reconstructed proxy TV matches the original at most layers, and a fitted hidden-state map improves intermediate decoding. Decomposing it, the early-layer vector undergoes a large reflection (it decodes to unrelated tokens before its effect begins, then decodes to task words once the rotation is applied) while the late-layer vector is barely reflected and mostly rescaled — cosine between θ and Qθ rises with depth. The correlation between reconstruction accuracy and the estimated logit discrepancy is **-0.4914** (p = 0.0042) over the 32 layers.

## Limits and open problems they name

The authors give no limitations section in the main text and no seeds, confidence intervals or permutation nulls for the mechanism counts. Several limits are visible and are the entry's own reading. The OV reconstruction works for Llama3-8B, Llama3.2-3B, Qwen2.5-32B and Yi-34B but **not** for three of the seven models, so the "attention is the dominant low-level channel" claim from reconstruction is model-dependent even though the ablation arm holds everywhere. The linear transport is fitted and evaluated on SST-2 prompts and on the same training split used to fit the LTVs, then tested on a separate set of hidden states — but the fit is on one dataset and one task at a time, and the residual gap between LTV and its OV reconstruction is explained by assertion. Cross-task generalisation is asserted to be constrained by label-space overlap from two probes (SNLI and Capital). The 35-LTV similarity analysis is 5 seeds per task and no interval. The Myopic generation evaluation uses an LLM as the rater, which the LLM-usage statement declares.

## What we take from it

- **A fitted linear transport matrix is the cheapest white-box surrogate this survey has seen, and the paper gives the discipline for fitting it.** Regressing on the clean intervention vector alone is rank-1 degenerate — the OLS/ridge solution is literally a scaled copy of the vector, so reconstruction "succeeds" by construction. Perturbing the vector with isotropic noise at a fixed SNR (noise norm fixed at half the vector's norm) makes the problem full-rank and makes the fit falsifiable. Method for us: **any surrogate we fit to predict a downstream state from an intervention must be trained on a perturbed neighbourhood of the intervention, with the perturbation scale printed.**
- **Polar decomposition is the right readout of a transport matrix, and the depth trend is the finding.** Rotation and stretch are separable, and they swap roles with depth: early vectors get steered onto the label subspace by layers in between, late vectors are already there and only get resized. Framing for us: **when we write a linear model of how an edit propagates, we report the rotation angle and the stretch factor per layer as two curves, not one operator.** It also explains the lag between injection and the first behavioural change without appealing to nonlinearity — the intervening layers are the rotation.
- **Attribution by projected gradient to a component class, then ablation to confirm, then a contrasted alternative reconstruction to exclude — that is a three-step circuit claim, and it is stronger than any one step.** The MLP arm is what turns "heads matter" into "heads carry most of it"; the residual-only arm is what excludes the trivial explanation that the vector simply rides the stream to the unembedding. Method for us: **any component-class attribution carries a competing-class reconstruction, not just the winning one.**
- **A single trained vector carries task behaviour, and it is small.** d parameters reaching 92.89 % on SST-2 at a rank-1 LoRA's accuracy with fewer FLOPs is a benchmark: any steering vector we propose should be reported against a trained-vector baseline of the same parameter count, not only against humans or ICL.
- **Warning about stability under selection.** The key-head set is defined by top-10 % saliency after the injection layer and never cross-validated for stability across seeds or datasets; the paper's Figure 7 aggregates over datasets assuming the set is stable. Given run 1113's atom-level instability result, we treat a named head set of this kind as a property of the saliency ranking and quote it as a set size, never a member list.

## Tags

unit: direction | head | layer | whole-model
form: replacement-model | causal-abstraction | direction | steering
method: training-interpretable | patching | ablation | steering | weight-analysis
eval: downstream-task | ablation | prediction/simulation | benchmark
goal: understanding | science | control/editing
