# Forgetting by Rewriting: Exact Unlearning for Written Networks, and Why Output Scores Cannot Prove Forgetting

- **Key:** arxiv-2611.41496
- **Authors / organisation:** Soumik Bhattacharjee, Musa Tur Farazi, Md Nasir Uddin (BUET, Dept. of CSE), Tishna Sabrina (University of Asia Pacific, Dept. of EEE), Chowdhury Mohammad Rakin Haider (BUET, Dept. of CSE)
- **Date:** 2026-11-30
- **Link:** https://arxiv.org/abs/2611.41496
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
Deleting a person's data from a model is meant to reproduce the model that would have been trained without
it, and retraining from scratch is the only obvious way to get that. Shortcut methods are cheap and the field
scores them by what the model outputs — accuracy on the forgotten class, membership attacks, agreement with a
retrained model's logits. The authors ask two questions that turn out to have opposite answers: can a cheap
deletion be *provably identical* to retraining, and can any output-level test show that data are really gone
from an ordinary trained network? The larger point is a claim about the form proof takes: for one class of
models, correctness is a statement about how the model is computed, and for the other class no statement about
its outputs can carry it. This bears directly on our problem because it is the sharpest available argument
that a black-box behavioural reading — a score computed from what the model says — is blind to a structural
fact that an internal reading can see.

## What they studied
Two model families, deliberately opposed. **Written models** built in four stages — Write (a fixed feature map
designed before any data: 544 hand-designed edge and colour filters on CIFAR-10, then pooling and a fixed random
projection to d = 1,024; or a frozen DINOv2 or CLIP backbone), Fit (ridge read-out solved from stored sums),
Select (the ridge strength chosen from a fixed grid by validation score), Augment (hard-label self-training on
an unlabelled pool for a few rounds). Data is D = L ∪ U ∪ V; the setting used throughout is 1,000 labels, 44,000
unlabelled images, 8 ridge strengths, 3 self-training rounds. **Trained networks** are small CNNs on MNIST and
Fashion-MNIST and ResNet-18 on CIFAR-10 (also VGG-16-BN, CIFAR-100 and SVHN in the appendix). The unit of
analysis is the **weight that carries a datum**, and secondarily a hidden layer's activations as read by a small
linear probe.

## How they did it
For written models the authors exploit that every weight matrix in the pipeline solves a linear system whose
data dependence is only through sums. A deletion subtracts the deleted points' terms from the sums and the
weight change is then a closed-form downdate (Sherman–Morrison–Woodbury), computable from the deleted points
alone. The hard stages are the discrete ones: the selected ridge strength and the round-by-round pseudo-labels
are argmaxes, and a small weight change can flip a choice — so they compute a bound on how far each score can
move, divide the top-1/top-2 gap by the feature length to get a *margin*, and observe that a choice whose margin
exceeds the bound cannot flip. Only borderline validation points and pool images are rechecked; a certificate
tries to prove up front from the deleted points alone that nothing flips. Deletion is then compared with a full
rerun and with retraining, over 2,400 requests across CIFAR-10, CIFAR-100 and Tiny-ImageNet (240 from all three
splits, 1,920 more from repeat orders), including through model selection and self-training.

For trained networks they first prove an impossibility, then test heuristically against it. The constructive
proof pads any model with the original's hidden features connected to the output by zero weights, producing an
output-identical model that carries everything; deleting the forgotten class's output unit is the corollary.
Their replacement check trains a *band* of models from scratch without the forgotten data at different seeds,
computes a linear-probe score at every layer, and calls the distance to the band's mean the ProbeGap. Their test
edit is a closed-form **projection edit**: at a chosen layer, find the k directions in which forgotten activations
differ most from kept ones after whitening by the kept covariance, remove them, and fold the projection into the
layer's weights — no gradient steps. The backdoor case study poisons 1% of CIFAR-10 (BadNets patch, Blended noise
image, WaNet warp), gives the defender only 10% of the poisons, applies the edit at the last or a middle layer
chosen on validation data, and then compares attack success at the output against a new read-out trained on the
edited model's features and against one fine-tuning step on clean and poisoned images.

## What counts as an explanation here
Two quite different objects. For written models, the explanation is a **certificate**: a proof-carrying
computation, where the stored state (sums, per-point margins) plus a bounded weight change is enough to say with
certainty which discrete choices could move and which cannot — complete for the pipeline it covers, and predictive
in the strongest sense, since it returns exactly the counterfactual retrained model. For trained networks the
explanation is an **internal comparison**: a per-layer probe score read against a distribution of retrained models.
It is explicitly partial — the authors say a method could hide information in a layer they did not probe, which is
why every layer is reported — and it is used not to certify but to classify a method as still-holding-the-data,
inside the band, or over-unlearned.

## How they judged success
Exactness: weight distance to the retrained or rerun model (relative difference, reported at 1e-9 and 1e-12 scale),
and whether predictions and selected hyperparameters are identical. Privacy: a U-LiRA-style membership attack
against the new model alone (target: chance, matching retraining) and against the old and new models together.
Fooled-ness of outputs: forget accuracy and attack success rate (ASR) at the output, set beside probe scores at
every layer and against the retrained band; relearning by a fresh read-out on hidden features; and recovery after
fine-tuning steps. Practicality: median wall-clock per deletion versus a rerun, and versus certified removal and
SISA. Pre-registration: 131 predictions written in a dated notebook before each run, scored held / partly failed
/ failed, with the failures named.

## What they found
Every cheap deletion matched retraining: 2,400 of 2,400 requests, weights within 6.8·10⁻¹⁰ after 1,000 chained
deletions on one read-out, and within 6·10⁻¹² for the whole four-stage pipeline, with identical ridge strength and
all 3×44,000 pseudo-labels. The certificates rarely fire and that is not a problem — the winning ridge strength
usually leads by one validation point and the smallest pool margin sits near zero, so pseudo-labels do flip
(hundreds per round on the written arm, a few on the backbone arm) and the exact rechecks do the work. Exactness
is not privacy: against the new model alone the attack is at chance, but an attacker holding both models recovers
the deleted records at AUC 0.953 for a batch of 250 and 0.9998 for a single deletion (0.89–0.98 across other
backbones and datasets; 11–36% TPR at 0.1% FPR). Speed-ups are bounded: 52–70× over retraining for refactorising
from updated sums (158–193× for a chained inverse update), and the ceiling is about 3N/d rather than N/|F| because
the new solve costs roughly d³/3 regardless of request size; with 100–200 classes and labelled-point deletions the
gain falls to about 3×.

On trained networks, across 14 forgetting methods, almost every one — including the trivial delete-the-output-unit
— reaches at most 0.6% forget accuracy on MNIST, so outputs cannot rank them. Probes can: delete-unit leaves every probe exactly
where it started; gradient methods let a fresh read-out relearn the forgotten class above the retrained band;
projection edits fall below it, i.e. they over-unlearn. No heuristic method sits inside the band on every probe.
The backdoor case is the demonstration: retraining on the 10% of known poisons keeps the trigger at 94.8, 99.9 and
76.1% ASR for BadNets, Blended and WaNet; the edit drops it to 1.5, 7.8 and 5.5% at a cost of at most 0.2 clean
accuracy points — and yet a read-out trained on the model's own pre-edit features recovers 94, 100 and 73%, one
training step on 120 clean and 8 poisoned images returns the attack to 97, 100 and 76% while a clean model stays at
1–2%, and the trigger probe on a CIFAR-100 run still reads 88% before the edit against 0.3% for a clean model. On a
random 10% forget set the edit has nothing real to remove — the chosen directions look random, ‖δ‖² sits 0.90–1.08
times the population-whitened null, and the edit mostly lowers confidence everywhere. Of 131 pre-registered
predictions, 70 held, 40 partly failed and 21 failed; among the failures, chained-update drift reached only 0.9–9.6×
rather than the predicted tenfold, and the certificate pass rate was 55% rather than the predicted 95%.

## Limits and open problems they name
The guarantee covers every weight only on the fully hand-written features, and those are weak: 49.2% CIFAR-10
accuracy before self-training and 45.5% after. On a frozen backbone exactness covers only the downstream data,
because the backbone was trained on other people's data — so anyone in that data cannot be removed by this method,
which the impact statement says plainly. The exact rechecks need the pool features stored, up to 1.14 GB, and are
only about 3× faster than a rerun for labelled deletions with many classes. No privacy mechanism is tested or
specified; the authors say hiding the requester would need noise calibrated to a proven sensitivity bound, which
they neither establish nor try. The projection edit's bound covers the edited layer only, its layer rule was fixed
after three seeds, it fails for Blended at 5% poisons, and it loses to SalUn on ASR, so the authors state outright
that it is not a defence. Baselines were run with one schedule (ABL) or none (I-BAU), and no language model is
tested anywhere.

## What we take from it
**A method, and it is the sharpest thing in the folder for our own reporting.** For any claim of the form "the
model does not represent X", the paper supplies a constructive recipe: build a model with identical outputs on
every input whose hidden state provably still contains X, then check whether the candidate test can tell them
apart. If it cannot, the test is a statement about the readout and not about the representation. That is a cheap
adversary for every behavioural check we ship, and it says exactly what our intervention must read: the internal
state, not just the output distribution.

**A measure, and it is the right shape for our interventions.** ProbeGap — per-layer probe score minus the mean of
a band of models retrained under the counterfactual — is a *distribution* of correct answers rather than one
retrained reference, and it separates two failure directions that a single-sided check merges: still carrying the
information, and having destroyed more than the counterfactual would. Our intervention claims should be scored
against a band, and both signs reported.

**A framing worth stealing for validity.** "Written," i.e. weights whose every input is either data-free or
deletable, is a design-time precondition for exactness, and the paper derives it rather than assuming it: a feature
map fitted on the data breaks the guarantee even though the read-out on top of it is a closed form. We should ask
the same question of our own decomposition — which parts are computed from data and which were fixed in advance —
before attributing a guarantee to the whole.

**A warning about attributing a metric to a mechanism.** Exact is not private is a one-line demonstration that the
property proven and the property a user cares about are different, and the 0.9998 single-request membership AUC is
what that gap looks like numerically.

**A dataset/measure we can copy at near-zero cost.** The pre-registration ledger (131 predictions, dated before
each run, verdicts scored, failures named, declared deviations listed) is the most honest reporting artifact in the
folder, and it includes its own conceptual defect — the notebook is self-attested with no per-entry timestamps.

## Tags
unit: layer | weights | whole-model
form: causal-abstraction | probe | description
method: weight-analysis | patching | ablation | other
eval: patching | prediction/simulation | faithfulness | benchmark | ablation
goal: evaluation-of-methods | safety/auditing | understanding
