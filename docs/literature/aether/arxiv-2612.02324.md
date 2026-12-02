# Physical Robustness under Equation Corruption

- **Key:** arxiv-2612.02324
- **Authors / organisation:** Bum Jun Kim (The University of Tokyo), Takashi Furuya (Doshisha University, RIKEN AIP)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02324
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML, the only build; abstract, S1 Introduction, S2.1 on admissible specifications and the worst-case risk, S2.2 on the nominal-plus-sensitivity decomposition with Proposition 1, S2.3 on anchored response fidelity with Theorem 1, S3 on the response diagnostics, the baselines and the three interventions with Corollary 1, S4.1 on protocol, backbones and reporting conventions, S4.2 on all six tasks plus the worst-severity and tail summaries, S5 Conclusion, the AI-use and Reproducibility statements; Appendices C.1-C.3 (grid certificate Theorem C.1, model-state tangent certificate Theorem C.2, finite-response certificate Proposition C.1), F, G on severity grids and shared settings, H on the seed protocol and paired inference, I with Tables 7-18 read cell by cell, J on the field-versus-diagnostic trade-off audit, K on the weak-backbone replications and L on scope. Appendix A's notation list, D's regularized-inverse extension, B's related-work positioning and E's proof bodies were read as section maps only; the References block as structure only; no value was taken from a plotted point in Figures 1-5, which were read through captions and restating prose)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Robustness in machine learning is taught as invariance: perturb the input, hold the label fixed, and
reward a model whose prediction does not move. The authors point out that this template is wrong for a
surrogate of a physical solver, because a change to a coefficient, a forcing, a boundary condition or
an initial state *moves the correct answer*, and a change to the mesh or the sensor moves how the
correct answer is measured. Under the standard template the best "robust" model is the one that
ignores the change, which is also the one that is most wrong. They want robustness redefined as
**response fidelity** — the change in the prediction has to match the change in the truth in both
direction and magnitude — and they want that criterion turned into something that can be measured,
certified and trained toward. The larger goal is an evaluation rule that a scientific surrogate can be
judged by when it is used inside a design or control loop that varies the governing system.

## What they studied
Six specification-shift tasks on neural PDE surrogates. Four tasks on 1D viscous Burgers (viscosity
shift with targets recomputed by a pseudo-spectral solver, public multi-viscosity Burgers trajectories
from PDEBench used as labels directly, evaluation-mesh shifts and initial-condition shifts, the last
two evaluated with the same viscosity-trained checkpoints and no extra training), and two on 2D Darcy
(forcing shift, boundary-data shift) with a finite-difference elliptic solver as the target generator.
Backbones: FNO, a softmax-attention operator transformer, a 1D convolutional residual network and a
coordinate-conditioned DeepONet-style model for Burgers; a 2D ConvResNet and a padded 2D FNO for
Darcy. The unit of analysis is not an internal representation at all — it is a **difference of
outputs over a pair of specifications**, `A(z_δ) − A(z)` judged against `S(z_δ) − S(z)`. Nothing
inside a backbone is inspected, probed or edited; the paper is a study of the stimulus and of the
loss function, not of the model's mechanism.

## How they did it
They first define what counts as an admissible change: the specification vector collects the domain
and operator, coefficient, forcing, initial and boundary data, physical parameters, discretization map
and observation map, and a perturbation is admissible if the changed problem still satisfies
compatibility, positivity/ellipticity and a well-posedness-and-comparability condition. Severities are
then laid out on a grid, split into those seen in training and those held out for evaluation, with
every mesh and initial-condition severity held out. The core instrument is a decomposition: the error
at a changed setting is the nominal error plus the mismatch in the model's *sensitivity* to the change
plus a remainder, so a low error at the nominal setting says nothing about the second term. They turn
this into three diagnostics computed per pair — an excess amplification factor (model response norm
over a floor-stabilised true-response scale), a sensitivity-alignment error (norm of the difference
between model response and true response, same scale) and a solution-normalised robust error — and
they ship a reference implementation with the floors (`τ` equal to a ten-thousandth, an absolute floor
of one hundred-millionth) and a per-sample-then-average convention. Then they train five recipes with
five matched seeds each: clean, input-noise augmentation with nominal labels, parametric training on
changed specifications *with correct changed labels*, a sampling-matched weighted-parametric variant
without the physics penalty, and finite-grid adversarial training that backpropagates through each
sample's worst changed-target loss on the seen severities. On top of those they add three
interventions: stress augmentation with a PDE residual penalty (PASA), a response-matching loss that
penalises the difference between the model's response and the true response (PhySA), and a linearised
tangent-residual penalty on top of PhySA (ISF). Gains are paired per seed against the parametric
baseline, with Student-t intervals on the seedwise percentages, two-sided paired t-tests on the raw
pairs, and Benjamini-Hochberg correction over a pre-specified family of thirty-six comparisons.

## What counts as an explanation here
Not an explanation of a model in the interpretability sense, and the paper does not claim one. What it
offers is a **criterion plus a certificate structure**: a model is physically robust if its response
to an admissible change tracks the true response, and that claim is supported by three nested bounds —
a path integral of the sensitivity mismatch (local bound), a bound between response-alignment anchors
that separates nominal error, anchor-pair mismatch and a curvature term falling as the square of the
anchor spacing (anchor theorem), and a finite-grid certificate that turns a worst-severity grid
estimate into an upper bound over the continuous severity family by paying a discretisation term and a
sampling term. The understanding is of the *stimulus space* — which changes are equivalent to
representation changes versus solution changes, how the error propagates along a path in that space —
and it is explicitly partial: the certificates require regularity (twice differentiability, curvature
bounds, stability constants) that the experiments do not measure.

## How they judged success
Primary: held-out relative L2 field error on severities excluded from training, paired against the
changed-label parametric baseline with seeds, intervals and BH-adjusted q values. Diagnostics: the
excess amplification factor (reference value one when the physical response sets the denominator),
sensitivity-alignment error and solution-normalised robust error, all reported as means over seeds and
held-out severities with standard deviations. Secondary summaries: worst held-out severity, a
90th-percentile severity-cell tail, and task-specific quantities of interest (relative energy error,
peak absolute error, PDE residual RMSE). Controls named and used: the sampling-matched
weighted-parametric baseline isolates the physics penalty from the extra sampling; the finite-grid
adversarial baseline is a matched robust-optimisation recipe on the same grid; the parametric
changed-label baseline isolates *extra supervision* from any objective change; a secondary tier of
weaker backbones (DeepONet-style, FNO2D on Darcy) is reported as within-architecture replication
rather than as evidence about an operator family; and qualitative figures select their case by a
pre-specified statistic of a baseline model without consulting the intervention.

## What they found
The headline is a separation between nominal accuracy and response behaviour. A parametric FNO on
Burgers viscosity reaches a held-out field error of 0.0181 against 0.0106 clean and is therefore
reportable as a success, yet its mean sensitivity-alignment error is 0.50 — its response error is half
the true response magnitude — and its excess amplification factor is 1.31 rather than one: it
overshoots. The label-preserving recipes fail outright here: clean-trained and input-noise-trained
FNO error goes from 0.0310 and 0.0413 at the nominal setting to 2.9671 and 2.9011 at the hardest
held-out viscosity, with held-out amplification factors around 65.

The interventions trade differently by perturbation, and the paper's own summary is a decision table
rather than a winner. Response alignment pulled the response mismatch on public multi-viscosity
Burgers roughly sixfold, from 5.98 to 1.01 (ISF: 1.02), while lowering field error from 0.2042 to
0.1393 (PhySA) and 0.1379 (ISF), 29.0 and 29.7 percent, at unadjusted p of 0.0287 and 0.0263 but
BH-adjusted q of 0.0814 — that is, suggestive and above the five-percent false-discovery threshold the
paper set. Stress augmentation with a PDE penalty cut evaluation-mesh error by 21.5 percent (0.0125 to
0.0098, q 0.0027) and initial-condition error by 16.2 percent (0.0078 to 0.0065, q 0.0024) on FNO,
and improved both for ConvResNet1D viscosity shifts (11.7 percent, q 0.0389, with alignment error
falling from 0.990 to 0.248). Adversarial training, the standard robustness remedy, *increased*
initial-condition error by 27.8 percent and made mesh error worse by about the same fraction
(0.0136 to 0.0160), and the authors attribute this to a worst-case objective on the seen severities
pushing the model away from the response the held-out severities demand. On Darcy the baselines were
already well aligned — parametric amplification factor 1.0027 for forcing, alignment error 0.1053 —
so only boundary shifts moved significantly (6.4 percent, q 0.0389) and the forcing gain was
near-neutral (3.4 percent, q 0.0814). The trade-off audit is the honest part: several rows are
field-only or diagnostic-only. On FNO viscosity, alignment cut the alignment error from 0.474 to 0.186
but *raised* field error from 0.0177 to 0.0292 and the worst held-out severity got worse; on the
trainer's own mean field error, PASA's gain over parametric for FNO viscosity was 1.9 percent with an
interval spanning zero.

## Limits and open problems they name
The certificates are conditional: the anchor bound needs a curvature bound the experiments never
estimate, the finite-grid certificate needs loss and Lipschitz constants that are not measured, and
the pathwise bound needs stability constants; the paper says the grid estimates are measurements, not
worst-case guarantees. The tangent certificates assume the linearised operator is invertible with a
bounded inverse along the path, so near-singular regimes are where they are weak, and the
model-state form charges an exponential drift factor for substituting the model's state for the true
solution. Severity grids are bounded by comparability — a viscosity low enough to thin the shock below
the grid spacing measures the label rather than the model — so the held-out extremes are bounded by
design. The paper states coverage is a slice rather than a survey: six tasks, one dataset family per
PDE, backbones that are small, five seeds that characterise seed variance and nothing else. The
trainer's own nulls are reported: two of the three alignment comparisons fail BH correction at the
family threshold, ConvResNet1D alignment *hurts* under initial-condition shifts (0.0334 against 0.0321
parametric), and PASA does nothing on either Darcy task. The regularized-inverse extension of the
theory is not tested at all.

## What we take from it
Four things, in order of how directly they bear on our work.

First, and this is the transferable instrument: **when the target itself can move, score the response
and not the error.** Three diagnostics done right here — the ratio of model response magnitude to
true response magnitude with one as the matched reference, the norm of the difference between the two
responses normalised by the true response, and changed-target error normalised by the physical
response — cost one extra forward pass per pair and can be applied to any probe or steering vector
whose value is supposed to change with a feature of the input. A probe that reads a concept at one
level and an altered level should carry its *response* between the two, and the ceiling on that is
exactly what a pair-based readout is missing in most of what we read. Second, a warning about our own
"mechanism changed behaviour" claims: the same paper finds that the standard robust recipe (minimax on
seen severities) makes held-out behaviour worse, because it optimises the worst case of the wrong set.
Any intervention evaluated on a grid should report a severity that was never in the grid. Third, a
reporting rule this folder keeps rediscovering: a mean over severities can hide the hardest one, and
the paper states that its own top field-error row gets 3.9 percent *worse* at the worst held-out
severity while the mean improves. Fourth, on honest instruments: the paper separates a descriptive
ratio computed from averaged means from a paired seedwise gain, and says in the appendix that the two
do not commute — a distinction worth keeping whenever we quote a percentage from a summary table.

## Tags
unit: whole-model
form: description
method: other
eval: benchmark
goal: evaluation-of-methods
