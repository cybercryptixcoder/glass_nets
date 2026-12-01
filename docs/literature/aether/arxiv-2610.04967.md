# One Token Can Be Enough: Bridging Prompting and Activation Steering with Prefix Steering

- **Key:** arxiv-2610.04967
- **Authors / organisation:** Xudong Zhu, Zhihui Zhu — Ohio State University (NSF grants IIS-2312840 and IIS-2402952 acknowledged; Ohio Supercomputer Center and NAIRR Pilot compute); cs.LG
- **Date:** 2026-10-04
- **Link:** https://arxiv.org/abs/2610.04967
- **Kind:** paper
- **Read from:** full text (arXiv HTML build, v1, the only build) — abstract, S1–S6 including Conclusion, Appendices A (datasets, splits, layer and strength selection, generation and judge protocol), B (the constructed-displacement-to-DiM comparison, the two operators, the strength schedules, DiM), C (the five judge prompts and the five baseline system prompts), D.1–D.7 (all main proofs with explicit constants), E.1–E.2 (multi-head matching, necessity and sufficiency, and three worked counterexamples); references skimmed for attribution only; Figures 2–7 read through their captions, **no number taken off a plotted point or line band**
- **Relevance to us:** 3 (central)

## What they wanted, and why

Prompting injects control through the input context and keeps working for the whole generation; activation steering injects a continuous edit and is usually repeated at every generated token. The authors want to know whether these two control mechanisms are the same mechanism seen from two sides — whether editing a representation that is already in the context can reproduce what an added prompt token does to attention — and if so, whether steering therefore only needs to act briefly, like a prompt, to hold a behaviour for the rest of the generation. The practical stake is the control–capability trade-off: prior work says prompting often wins it, and the authors suspect full-generation steering pays capability for control it does not need to pay. The larger goal is an account of *how a lasting behavioural effect is carried forward* after a bounded intervention.

## What they studied

OLMo 3 7B and 32B (the attention-geometry experiments use OLMo 3 7B with 100 examples), plus Qwen3 1.7B and 14B for the behavioural sweep. Unit of analysis: **one attention head at one layer** for the theory and the matching experiments (query, key and value projections, and the residual-stream representation of a single token position), and **one generated response** for the behavioural part. Five tasks: safety on HarmBench, sentiment on SST-2, politeness on PoliteGuard, and two MATH-500 instruction-following tasks that differ only in the required final-answer format (`\boxed{}` versus plain text). Two operators: plain additive steering and COAST, which holds the norm and drives the cosine to a target.

## How they did it

Three steps. (1) **Theory.** Holding all pre-intervention context representations and the query fixed, they ask what displacement `r` added to the final prompt token's representation makes the steered head output equal the head output when an extra prompt token `p` is appended. Solving it needs the steered value to become the attention-weighted average of the two values and the steered weight to become their sum; the first pins `r` up to the kernel of `W_V`, the second uses a vector in that kernel (a key direction that does not move the value) to supply the exact log-weight change. The result is a closed-form `r`. Two lemmas follow: a transfer lemma giving the affine set of query perturbations `W_Q(h'-h)` orthogonal to a two-dimensional subspace `U` that preserve the match exactly, and a lemma bounding the error linearly in the distance from that set, with an explicit constant built from the spread of values and the key norms. The multi-token version replaces the pair with a block (steered positions plus prompt positions) and replaces `U` with the column space of the key differences plus the kernel direction, which shrinks `U⊥` as more tokens are added. (2) **Empirical geometry.** At a matched reference point they fit a displacement, then perturb `W_Q h` along directions in `U` versus directions in the full projected space, and plot attention-output error against distance from `U⊥`. They also vary the number of prompt tokens and steered tokens separately. (3) **Behaviour.** Prefix Steering applies an *existing* DiM direction and an existing operator over the first `k` positions from the final prompt token and then stops. Layer and strength are chosen jointly per model–concept–operator on 50 held-out tuning examples from nine candidate depths (10% to 90%), maximising control subject to keeping at least 80% of the unsteered MMLU-Pro score; strengths are four additive coefficients and five COAST target angles. Responses are judged by one LLM judge (safety, sentiment, politeness, format-match), with capability read as MMLU-Pro accuracy for concept control and MATH-500 answer accuracy for formatting.

## What counts as an explanation here

A **local mechanistic correspondence with an error term**: a stated sufficient condition for one token's edit to stand in for one prompt token's attention contribution, the set of hidden states on which the correspondence survives, and a bound on how fast it degrades outside that set. It is explicitly partial — single layer, fixed states, one head (multi-head treated in an appendix as a joint linear system, not solved in general) — and it predicts an attention output, not a behaviour. No claim about weights beyond `W_Q`, `W_K`, `W_V`.

## How they judged success

Theory: exact equality of head outputs (proofs with explicit constructions), and the explicit bound as a function of distance to the matching affine set. Geometry: dimension of `U⊥` versus token count; attention-output error versus distance from `U⊥`, with perturbations sampled from `U` (sensitive) versus the full projected space (random), reported as mean with sample standard deviation over 100 examples. Behaviour: control rate and capability accuracy under a matched comparison across durations, with full steering, prompting, an unsteered model, and four alternative strength schedules (linear decay, exponential decay at τ = 128, DAS at a cap of 2, ACT at A = 12, β = 0) as the comparators; a strength lemma predicts the single-token strength that should match full steering and is checked against measured attention-output discrepancy. No significance testing is reported on the behavioural comparisons.

## What they found

- The exact-match displacement exists under a single assumption (that some kernel vector of the value projection has a nonzero query-key inner product), and the same displacement works for a family of query perturbations, with error growing linearly in the distance from that family.
- In the real model (normalisation and positional encoding included, neither in the theory), error is near zero at zero distance and rises with distance, and the two perturbation samplers separate as predicted. `U⊥` shrinks as either prompt length or steered-token count grows, and more tokens produce larger matching errors.
- **Trading positions for strength has a closed form**: a single position must be steered by `λ` times the ratio of total attention weight on the steered block to the weight on the chosen position, and the residual error is first order in the size of the score change. The predicted strength produced the lowest mean discrepancy among the tested strengths in their check.
- Brief prefixes usually kept most of full steering's behavioural control while keeping more capability; longer prefixes bought modest extra control at a capability cost. Against prompting the picture is task-dependent: prompting was strong on sentiment, politeness and boxed-answer formatting, steering stronger on safety and on the *plain*-answer format, which the authors attribute to the plain format conflicting with the model's preferred habit of boxing.
- Prefix steering also changed how the **final answer** was formatted after a long chain of reasoning, so its effect outlived the intervention window — which is what motivates the closing open question.

## Limits and open problems they name

Fixed-state attention assumptions throughout: no claim of full-model equivalence across layers, and no claim of equivalence during free generation. The constructed displacement depends on the specific prompt, context and query, so it is not reusable; the authors fall back on DiM directions, whose cosine with the constructed displacement is positive but not shown to be large, and they defer "practical directions derived from the construction with reuse across inputs" to future work. Whether a brief intervention persists by changing a latent state or merely by seeding the generated context is left open, and the behavioural experiments cannot distinguish the two. Head-only matching is exact only for a projected residual update under a joint linear system in one appendix, with worked cases where head-wise solutions do not compose. Durations and strengths remain task-dependent and are tuned per cell.

## What we take from it

A **method and a measure**, and a warning. *Method:* the matching construction is a way to ask what an intervention is equivalent to — the same maths we want for any white-box predictor that says "this edit acts like that input". *Measure:* the (steered block weight ÷ single position weight) ratio is a concrete predictor of how much strength a one-site intervention needs to stand in for a multi-site one, computed from attention weights we can read off without training anything; it is exactly the kind of quantity our model must be able to produce before it can claim to predict. *Warning:* an intervention that stops early looks like a capability win, and it is — but the paper's own honest framing is that it cannot say why the effect persisted, which means a persistence claim from us has to be paired with a test that separates a state effect from a context effect (e.g. steal the continuation, or re-generation from the steered state without the steered tokens in context).

## Tags

unit: head, layer
form: description, direction, causal-abstraction
method: steering, ablation, other (analysis)
eval: prediction/simulation, benchmark, downstream-task
goal: understanding, control/editing, evaluation-of-methods
