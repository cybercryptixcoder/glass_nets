# Not Intruders, but Over-Amplified Directions: Rethinking Forgetting in LoRA and Full Fine-Tuning

- **Key:** arxiv-2612.03595
- **Authors / organisation:** Rongguang Liang; Renchi Yang (corresponding) - Hong Kong Baptist University, Hong Kong, China
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03595
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Recent work explains LoRA-induced forgetting through *intruder dimensions*: high-ranking singular
components of the tuned weight matrix that barely overlap the pretrained singular basis, which are
frequent under LoRA, rare under full fine-tuning, and causally implicated in forgetting. That account
also supplies a repair - shrink the intruders' singular values - but the repair silently shrinks the
whole fine-tuning update, so it is unclear whether the direction or the magnitude is doing the work.
The authors ask two questions: does a *plain global* shrink of the update do as well, and why does any
shrink toward the pretrained weights recover pretraining behaviour while leaving the fine-tuning task
intact? From the answer they derive a selection rule for which update directions to retract, computed
from the pretrained and tuned weights alone. The larger goal is a weight-level account of forgetting
that predicts, before any edit is run, what an edit to a small set of singular directions will cost.

## What they studied

RoBERTa-base on four encoder tasks (MNLI, QQP, SST-2, SNLI) with LoRA at ranks 4, 8 and 16 and with
full fine-tuning - 16 encoder settings in all - plus LLaMA-2-7B and LLaMA-3-8B on MetaMath, Magicoder
and Commonsense170K for the decoder transfer. The unit of analysis is not a neuron or a circuit but
the **fine-tuning update itself**: each weight matrix's update is split by SVD into rank-one
"update directions", i.e. singular value times outer product of singular vectors, pooled across all
adapted matrices. Forgetting is measured as the increase in masked pseudo-log-likelihood on a fixed
text cache relative to the pretrained model; task cost is the increase in training cross-entropy.

## How they did it

They first run a controlled comparison: shrink all of the intruder directions, shrink only the top
intruder, or shrink the entire update by a single scalar factor, each swept over its own grid of edit
strengths, and plot pretraining recovery against task cost. They then expand both losses to second
order around the tuned weights in the direction of the retraction, obtaining a first-order term for
pretraining recovery and a term whose leading contribution is task curvature, and pose two conditions
under which a small retraction helps: the pretraining gradient along the update is negative, the task
gradient along the update is near zero, and the task curvature is positive. They test the conditions
by fitting quadratic curves to measured recovery and cost versus retraction size, and test the
first-order prediction by regressing measured recovery on the predicted inner product across five
families of edits. For direction selection they derive a decomposition in which each direction's
first-order recovery coefficient carries a term proportional to that direction's energy (the squared
Frobenius norm of the rank-one component), motivate energy as a proxy, and select the top-k
highest-energy directions to shrink while leaving the rest untouched. Every method is scored at
**matched task cost**, by interpolating the global-scaling curve at the same task cost and reporting
the recovery advantage; ablations swap the ranking for highest first-order coefficient, a random
permutation, and the lowest-energy subsets on the same grid, and a norm-matched control holds the
edit size fixed while changing which directions are edited.

## What counts as an explanation here

A **local, derivative-level account of an edit**: the claim is that a first-order quantity computed at
the fine-tuned weights - the inner product of the pretraining gradient with the retraction - predicts
the size of the recovery, and that the cost is second order in the retraction. It is explicitly
partial and local: the authors say the expansion holds near the tuned weights, that the prediction
degrades as the retraction grows, and that energy is only an approximate ranking signal, not a
mechanism. It predicts relative recovery across edits well and absolute recovery only at small steps.

## How they judged success

Encoder comparison: mean matched-cost advantage over global scaling per setting, plus the largest
recovery achievable under a validation-accuracy drop cap of 0.5% (with tighter 0.25% and 0.1% caps in
an appendix table), against intruder-top, a spectral hard-thresholding method, a magnitude-pruning
method, TIES and a layer-wise schedule. Prediction quality: Pearson correlation between predicted and
measured recovery pooled over 147 edit points and within edit families, the zero-intercept regression
slope in the local range and over the full range, and R-squared of the quadratic fits. Ablations:
direction ranking by energy versus by the first-order coefficient versus random versus lowest energy,
norm-matched controls, and multi-seed reruns (32 runs over 11 settings). Decoder transfer: GSM8K
accuracy under MetaMath plus a four-benchmark retention mean, with TriviaQA and code benchmarks added
in an appendix.

## What they found

The plain global shrink is a strong baseline and beats intruder-only shrinking at matched accuracy
limit - on MNLI with LoRA rank 4 it recovers substantially more pretraining loss than intruder
shrinking at the same validation-accuracy bound - and it also works for full fine-tuning, where the
paper's own checkpoint table shows *zero* detected intruders yet the largest forgetting. The
conditions hold on the tested checkpoints with quadratic fits at R-squared of at least 0.998; on MNLI
with LoRA rank 4 the task-gradient projection is about 1.2% of the pretraining slope, and the measured
local slope is within 1% of the first-order prediction. Across 147 edit points the pooled correlation
between predicted and measured recovery is 0.955 while the zero-intercept slope falls from 1.05 in
the local range to 0.624 over the full range, so the quantity ranks edits reliably but overstates
large ones. Direction energy correlates with the first-order coefficient at Pearson 0.80 in the
example setting and its top-third overlap stays above chance in all 16 settings. Energy-based
selection has a positive matched-cost advantage over global scaling in all 16 encoder settings and the
largest advantage among baselines in 14; under the 0.5% accuracy cap it matches or exceeds every
baseline in 13 of 16, recovering between 31% and 93% of the initial forgetting (the three exceptions
are SNLI, where global scaling keeps slightly more accuracy at the same task cost). The direction
ablation is the sharpest result: on MNLI with LoRA rank 4, shrinking the high-coefficient, low-cost
set by 30% recovers 0.509 pretraining loss at a task cost of 0.0062, while shrinking the low-coefficient
set recovers far less and raising it by the same amount *increases* pretraining loss, so the
selected directions control forgetting rather than merely correlating with it. On the negative side,
intruder counts correlate with total update norm at Spearman 0.97 while their partial correlation
with forgetting after controlling for norm is near zero, and norm-matched controls recover more than
intruder-top in all six tested settings - the intruders are mostly a readout of update size. On the
decoder checkpoints the method improves retention over the tuned model by 0.7 to 1.1 points while
improving or holding GSM8K.

## Limits and open problems they name

The analysis is local and the authors say larger interventions, sequential fine-tuning and how the
energy ordering behaves under them remain open; forgetting is measured as pretraining loss on a fixed
evaluation cache, not as downstream capability. Higher-order effects accumulate at large retractions,
so the first-order quantity ranks edits but is not an exact estimate of a large step's effect, and
the authors say so.

## What we take from it

Three things. (i) **A weight-only predictor validated before use** - this is the closest thing in the
folder to the prediction half of a white-box model: a number computed from the pretrained and tuned
weights alone, before any edit is run, that ranks edits by their realised effect, checked by a
zero-intercept regression slope in the local regime and a correlation over the full range, with the
full-range slope reported separately from the local one. Copy the reporting: a predictor ships its
local slope, its full-range slope, its pooled correlation, and its within-family correlation range.
(ii) **The matched-cost comparison as the only fair currency for an edit.** Every method here is
priced at equal task cost against the trivial baseline, and the trivial baseline wins in a
well-known published claim's own setting - the lesson is that a clever selection rule must beat
"shrink everything a bit" at the same budget, and the budget should be normalised by edit norm as
well as by task cost. (iii) **A diagnostic correlation must be priced against norm.** The intruder
story is a warning for us: a quantity that tracks forgetting strongly (0.97 with update norm) can
have near-zero partial correlation once the confounder is controlled, and norm-matched controls
settled the matter in six of six settings. Any structural statistic we claim localises damage ships
its correlation with a magnitude confounder, its partial correlation after controlling for it, and
the norm-matched comparison.

## Tags

unit: weights
form: direction
method: weight-analysis
eval: downstream-task
goal: control/editing
