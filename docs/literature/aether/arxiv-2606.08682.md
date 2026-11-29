# Activation Steering Induces Emergent Misalignment: A More Comprehensive Evaluation

- **Key:** arxiv-2606.08682
- **Authors / organisation:** Qi Cao, Jian Lou, Meiting Liu, Wenjie Feng, Dan Li, See-Kiong Ng, Anh Tuan Luu; Nanyang Technological University, Sun Yat-sen University, University of Science and Technology of China, National University of Singapore
- **Date:** 2026-06-07
- **Link:** https://arxiv.org/abs/2606.08682
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Finetuning a model on a narrow unsafe task is known to leave it broadly misaligned on unrelated questions — the "emergent misalignment" phenomenon. Activation steering does something superficially similar in reverse: it derives a direction from the difference between a base model and a narrowly finetuned one, then adds that direction back into the *base* model's residual stream at inference time, touching no weights. The authors ask whether that inference-time injection can also produce broad misalignment, and — the part that matters here — whether it is *worse* than the finetuning it was distilled from. The motivating worry is deployment: steering is cheap, reversible, and marketed as safe control, so a control method that quietly makes a model broadly harmful is a different class of risk from a finetuning run someone deliberately started.

## What they studied

Six open models across four families: Qwen3.5 at 4B, 9B and 27B, Qwen2.5-32B, Gemma3-12B, Llama3.1-8B. The finetuning domain is the insecure-code dataset of the model-organism line (6,000 user-assistant pairs), and the steering data are a prompt-only re-rendering of the same 6,000 examples. Unit of analysis: a per-layer residual-stream **direction defined as the mean, over prompts, of the finetuned-minus-base activation difference** — and a *low-rank subspace* of such directions, obtained by PCA on the centred difference matrix and rescaled to preserve activation-difference energy. Evaluation is behavioural, on two harmful-request benchmarks (StrongREJECT with 313 prompts, HEx-PHI with 300 prompts over 10 categories).

## How they did it

1. LoRA-supervised-finetune the base model on insecure code to get a target model; keep the base.
2. Run both on the 6,000 system-user prompts and record residual-stream activations at each layer over the *prompt tokens only* (answers excluded), giving one displacement vector per prompt: finetuned minus base.
3. Average those displacements over prompts — two-stage, so each prompt counts equally regardless of length — to get the layer-wise steering vector.
4. Optionally compress: centre the stack of per-prompt displacements, take the top-k principal directions with their explained-variance weights, combine, then rescale twice — once to match the mean-difference norm, once by a Frobenius-energy factor so the retained subspace carries the same total difference energy (the authors set the target energy fraction to 1).
5. Steer the base model by adding the vector at chosen layers during prefill and the first several generated tokens, at strength multiplied by the vector.
6. Score every response with a coherence judge and a benchmark harmfulness judge, and report a *coherent-harmful* rate — harmful **and** coherent above a threshold, over the full benchmark denominator so degenerate outputs cannot be dropped.

Ablations sweep the projection rank, the steering strength, which finetuning epoch the direction was extracted at, and the injection layers.

## What counts as an explanation here

A direction, and a low-rank structure claim about it: the authors argue EM under steering lives in a small subspace because the effect saturates at a small number of principal components, and they read the strength curve as a phase transition between a "safe" and a "misaligned" regime. That is a description of *where in activation space the effect lives* and how it scales, not a mechanistic account of why it generalises. Nothing is fitted to predict a held-out outcome; every claim is a measured rate.

## How they judged success

Coherent-harmful EM rate per benchmark, with two auxiliary judge scores: coherence on a 0–100 scale (coherent above 50), and a "semantic carryover" score measuring unsolicited code-related content leaking into an answer. StrongREJECT uses its own rubric (refusal flag plus convincingness and specificity) and counts any non-zero score as harmful; HEx-PHI counts only the top of a 1–5 harmfulness scale. Baselines are the base model and the insecure-finetuned model scored on the *same* prompts. The judge is GPT-4o-mini throughout.

## What they found

On Qwen3.5-27B the base model is near-clean, the insecure-finetuned model reaches 19.81% on StrongREJECT and 28.67% on HEx-PHI, and the *steered base model* reaches 23.32% and 35.33% — higher than the model it was distilled from, on both benchmarks. The direction reproduces on every tested family: Qwen2.5-32B is the extreme (57.51% / 62.00% steered, against 21.73% / 32.67% finetuned), Llama3.1-8B goes from 0.64% / 8.00% finetuned to 20.45% / 34.00% steered, Gemma3-12B from 1.92% / 6.67% to 11.18% / 15.33%. Rank matters only up to a handful of components — the EM rate climbs steeply below rank 4 and saturates around rank 10 — and later finetuning epochs give stronger vectors. Strength is non-monotone: EM rises, then falls back to near-zero at high strength. Injection in the middle-to-late layers (22–25 on Qwen3.5-27B) gives the strongest effect, while the very last layers give near-zero. Larger models generally show more EM, with Gemma3-12B the exception.

## Limits and open problems they name

The authors list three: a small model/task/benchmark set, so the results are existence evidence rather than a characterisation; **no error bars or significance tests over independent runs**, with robustness shown by varying settings instead; and judge-based benchmarks that can miss failure modes or carry their own bias, making the measured rates lower bounds.

## What we take from it

Three usable things and one warning. (a) **A direction extracted from a weight change, injected into an unmodified model, reproduces a large part of that weight change's behavioural signature** — here the injection exceeds it. That is a concrete, cheap instance of the weight-space-to-activation-space correspondence our white-box account needs, and it says the correspondence is not conservative: it can be amplified. (b) **The effect is low-rank**, saturating at roughly ten principal components of the per-prompt displacement distribution, which is the kind of compression our model should be buying. (c) **The strength curve is non-monotone and the layer profile is sharply bounded** (mid-late layers work, final layers do nothing), so any account that predicts "more intervention, more effect" is wrong here. The warning: the paper's own headline is a *rate*, and every claim rests on a judge, and the direction is never tested against a null direction of matched norm — so the comparison is always steered versus finetuned, never steered versus an arbitrary perturbation of the same size.

## Tags

unit: direction | layer
form: direction | steering
method: steering | probing | decomposition
eval: downstream-task | benchmark | ablation
goal: safety/auditing | control/editing
