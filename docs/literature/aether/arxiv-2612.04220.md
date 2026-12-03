# StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL

- **Key:** arxiv-2612.04220
- **Authors / organisation:** Qihong Lin; Xinyu Xie; Huabing Yan - Huawei Technologies Co., Ltd.
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04220
- **Kind:** paper (arXiv v1 HTML build, cs.LG, arXiv perpetual non-exclusive licence, no code repository advertised on the build read)
- **Read from:** full text (Sections 1-7, References for structure only, Appendices A-F; Tables 1-5, A.1-A.5, B.1, C.1-C.5, D.1-D.3, E.1-E.2 and F.1 read cell by cell; Figures 1-6 used only through captions and the prose restating them, no value read off a plotted point)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Long chain-of-thought checkpoints keep generating after they have already reached a correct answer:
on a held-out 512-problem math set the 8B model is right on easy items almost always, yet most of its
thinking tokens arrive after the first right answer has appeared, in the form of "wait, but" reversals
and looping self-overturns that end at the token cap. Existing fixes either act on the output (hard
token caps, banning reflection words) without changing the habit, guess at a stopping point at run
time with confidence probes that misfire on these very checkpoints, or train a length penalty online
with a verifier. The authors ask whether the *timing* of stopping is itself stored in the base
weights and can be rewritten by one static edit, so that a single unmodified-at-run-time checkpoint
stops early on easy problems and keeps working on hard ones. A prior result by the same group found
that a static shift along the leading axis of an answer-free gradient matrix *lengthens* reasoning on
base models; this paper tries to run that recipe backwards.

## What they studied

Qwen3-8B (dense, dual-mode: a plain chain-of-thought template and a native long-thinking template)
and Qwen3.5-35B-A3B (hybrid mixture-of-experts, 256 routed experts, roughly 3B active parameters),
with boundary checks on Qwen3-0.6B and DeepSeek-R1-Distill-Llama-8B. The unit of analysis is
**whole-model weight space**: the top few eigenvectors of an empirical Fisher matrix built from
answer-free rollouts, the length-gradient vector, and their cosine alignment. Nothing in the paper
opens a neuron, head or attention pattern.

## How they did it

Three offline steps, no answers and no reinforcement learning. (1) *Extraction*: 512 math prompts,
four independent native-template rollouts each, split into an easy pool and a hard pool of 135
queries apiece - by coarse published difficulty labels on the dense model, by the model's own mean
rollout length on the MoE - then, for each pool, a centred **empirical Fisher** over per-rollout
sequence-gradient vectors and an answer-free **length gradient** formed as the covariance of the same
gradients with centred log-sequence-length; the top three eigenvectors of the easy pool are kept.
When more than ten percent of rollouts hit the length cap, each query's score energy is measured
inside a small fixed probe subspace and queries above the 85th percentile are down-weighted, so one
looping trajectory cannot own the leading eigenvector. (2) *Selection*: each candidate axis is scored
by **length coupling**, the absolute cosine between the axis and the pool's length gradient; axes
below 0.20 are dropped, up to two easy axes are kept and oriented to shorten, and on low-truncation
backbones one hard-pool axis oriented to *preserve* length is prepended and the compression axes are
Gram-Schmidt-orthogonalised against it (the protection axis is switched off on backbones that already
truncate heavily, because there it would push hard chains back into the cap). Axis weights are set
by normalised coupling, leaving one free scalar. (3) *Calibration and write*: the drifts quadratically
with step size, so on the same answer-free rollouts the scalar is solved in one or two iterations for
a target per-token forward KL set by architecture (a quarter of a nat per token for the dense model,
a twentieth for the sparse one); the update is written with iterative residual correction, because a
bfloat16 write below half a unit in the last place rounds to zero, and the process ends with 0.24 to
0.28 percent of parameters actually changed.

## What counts as an explanation here

A **direction-level, weight-space account of a behaviour**: the claim is that a particular low-rank
subspace of the weight space controls *how long the model keeps thinking*, that the direction is
identified from the model's own behaviour alone, and that a single move along it changes the stopping
rhythm. It is partial in a specific way the paper is honest about: the authors state that the
mechanism they infer is *state-dependent suppression of reflection tokens*, and they argue it from the
asymmetry of the probability drop rather than from any circuit. It predicts the sign and approximate
size of an intervention's effect on length, not what any unit computes.

## How they judged success

A 512-problem blind math set is the main arena (thinking mode at 16k, non-thinking at 4k), with a
512-problem arithmetic set, a 512-problem symbolic-logic set, 52 non-math multiple-choice subjects,
and a language-modelling perplexity check. Extraction, a development set and every blind panel are
strictly disjoint. The headline is a **hard/easy relative length-retention ratio** - the drop in hard
mean length divided by the drop in easy mean length - which is 1.00 under any uniform compression and
above 1 only when hard problems keep proportionally more of their budget; it is tested on a
log scale with query-level bootstrap intervals and a ten-thousand-resample permutation test under a
Holm correction across twenty hypotheses. Controls: an unstratified pool (the paper's counterexample),
ablation of the protection axis, ablation of the iterative write against single-step rounding, a
raw-gradient direction instead of a Fisher axis, a frozen-gate ablation, and boundary checks on an
under-saturated 0.6B checkpoint and a single-template distilled model. Baselines: hard token caps, dynamic
early exit across three thresholds, no-reflection-word suppression, and two 100-step online
reinforcement-learning runs from the identical backbone.

## What they found

On the dense 8B model the edit changes 0.28 percent of parameters, cuts mean math length by 57 percent
(from 4,485 to 1,918 tokens) at an overall accuracy of 92.3 against a base 92.6, cuts full-chain
reflection counts by 68 percent, and produces a hard/easy ratio of 1.18: the easiest level
loses roughly two-thirds of its tokens while the hardest loses about half. On the 35B MoE the edit
touches 0.24 percent, cuts length by 57 percent and *raises* overall accuracy from 83.3 to 93.3, with
a hard/easy ratio of 1.30 and with every held-out panel improved - arithmetic and symbolic logic at
+5.8 and +1.3 points at roughly half the length, non-math multiple choice at +14.3. An unstratified
pool on the same MoE does the opposite: length up 19 percent, accuracy down 6.0, hard/easy ratio 0.85.
Against the baselines on the shared 8B backbone, the edited checkpoint sits at the same mean length as
one cap-forcing setting (1,918 tokens) with higher accuracy (+4.5 points on math, +14.4 on symbolic logic
where the cap severs late variable binding), and beats early exit even at its strictest threshold by
13.7 points; the online length-penalized run peaks near step 60 and then collapses to 51.7 percent
accuracy by step 100, while costing 54.8 to 72.1 accelerator-hours against the edit's 12.3. The mechanism section reports a strong split: on solved
easy trajectories the pre-answer derivation is largely preserved while the post-answer tail drops 79
percent, and easy-minus-hard difference-in-differences of reflection probability is about one nat
below zero, which rules out a uniform logit offset. On the MoE, 99.81 percent of routed-expert
parameters are left untouched and language-modelling perplexity moves by 0.05 percent, against a
16.1 percent rise on the dense model, and the paper attributes the contrast to routing diluting the
continuous energy before the bfloat16 dead zone truncates the rest. Twenty hypotheses are tested and
seventeen pass the corrected threshold; the three failures are the protection-free and
single-axis variants, whose ratios sit at 1.09 to 1.10. The under-saturated 0.6B check fails on every
panel when its strongly coupled axis is reversed, which the authors read as a two-sided phase
boundary: under-saturated models should be pushed *up* in this direction, saturated ones down.

## Limits and open problems they name

The dense-versus-sparse contrast rests on one model pair, so pure-transformer MoEs and other families
are untested; the protected dense variant depends on coarse difficulty labels and costs 16.1 percent
perplexity drift while losing its difficulty adaptivity on non-math multiple choice; and direct
comparisons against budget-targeted online RL, shortest-rollout fine-tuning, and activation steering
are left for future work. The stopping rule the method implements (target KL by architecture,
truncation threshold by observed regime) is a design choice with two cutoffs, and the paper states it
is validated on four models.

## What we take from it

Four things. (i) **A per-direction scored gate before any edit is written.** Every candidate axis is
priced by a single computable alignment with the behaviour it is supposed to move, the threshold was
checked on 17 pools across four models and separates many axes that worked from several that failed,
and the axes that fall below it are reported as failing rather than silently down-weighted;
but read the sweep rather than the sentence - the unstratified dense pool's leading axis scores the
*highest* coupling in the table (0.505) and produces the worst outcome, and the protection axis used
in the MoE ablation sits at 0.139, below the cut, so the gate is decisive in aggregate and not per case.
This is the closest thing in the folder to a *pre-intervention* predictor of per-direction effect
size, and it is applied to whole-model directions rather than to inputs. Copy the reporting: the
alignment number, the pool it was computed from, and the pass/fail outcome per axis. (ii) **A
compression that must be adaptive, not uniform.** The headline metric is the ratio of the hard drop
to the easy drop, with all random and baseline comparisons run at a *matched* token budget and the
naive uniform version shown to score 1.00 by construction. (iii) **The stratification counterexample
is the most useful paragraph in the paper.** Removing stratification doubles drift on the dense model
and reverses the effect on the MoE, because the unstratified leading eigenvector is dominated by one
looping query that holds 91.1 percent of the leading mode's energy. Any estimate built from a small
batch of long-tailed samples - a probe, a Fisher axis, a covariance - can be owned by one outlier, and
the fix is a per-sample leverage cap, validated by printing the effective sample size and the
per-sample energy share. (iv) **A write that verifies the write.** The iterative residual correction
exists because the executed bfloat16 delta is not the requested delta, and the ablation against
single-step rounding shows a measurable loss of adaptivity (1.17 to 1.11 on the ratio). Any static
edit we make ships the *executed* norm beside the target norm. What this paper does not give us: it
predicts nothing per input; the "explanation" is a direction plus a behavioural asymmetry, and the
authors' state-dependent-suppression reading is consistent with the numbers but not established by
an intervention on internal states.

## Tags

unit: weights | layer
form: direction
method: weight-analysis | decomposition
eval: ablation | downstream-task | benchmark
goal: control/editing
