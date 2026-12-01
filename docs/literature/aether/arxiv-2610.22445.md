# Null Controls Are Necessary but Not Sufficient: Evaluating Acceptance Guards for Scientific Discovery and Interpretability

- **Key:** arxiv-2610.22445
- **Authors / organisation:** Tianyu Wu (single author; affiliation listed as Project Aether, contact address at Illinois)
- **Date:** 2026-10-15
- **Link:** https://arxiv.org/abs/2610.22445
- **Kind:** paper (workshop paper, XAI4Science track; CC BY 4.0)
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Automated discovery systems propose explanations -- a reduced dynamical description, a map between two
networks' representations, a labelled feature -- and then accept whichever proposal passes some test. The
question is whether passing that test establishes the claim the proposal is making. The author's answer is
that it often does not, and that the gap has a specific shape rather than being a matter of tuning. The
framework is generalised across two domains: physical descriptions built by four executable operations, and
two standard neural interpretability settings (linear CKA between models, and SAE feature enrichment). The
larger goal is an evaluation protocol for acceptance criteria themselves, not for any single method.

## What they studied

Two families of object. In physics: four operations for revising a description -- removing unobservable
parameter directions (L1), changing the dynamical variables via coarse-graining (L2), transferring a
conserved structure between systems (L3), and positing a missing conserved quantity from an imbalance (L4)
-- run on a constructed lattice gauge model, constructed slow-fast systems, and the public `dysts` suite of
137 published chaotic systems, 129 of them finite-dimensional. In interpretability: Pythia 70M/160M/410M
model pairs, ESM-2 8M/35M/150M pairs, and TopK sparse autoencoders on four Pythia model-layer arms. The
unit of analysis is **one candidate description** and, separately, **one candidate correspondence or one
candidate feature**.

## How they did it

The protocol separates two kinds of test. A **structural (descriptive) guard** is computed on the data the
candidate was fitted to -- closure error of a reduced law, held-out R-squared or CKA for a map, enrichment
ratio for a feature. A **consequence test** requires the candidate to commit to an outcome on data it was
not fitted to: does the reduced description preserve independently chosen observables, does a perturbation
transferred through the fitted map produce correlated output shifts in the second model, does ablating the
feature damage prediction of its own concept more than prediction elsewhere. Three rates are then reported:
null acceptance (fraction of a typed null suite passing the structural guard), positive acceptance (fraction
of known-good candidates passing), and consequence agreement (fraction of accepted candidates that also pass
the consequence test). The null suite is explicitly typed rather than pooled -- degenerate, randomised,
correspondence-breaking, structure-preserving, task-confounded, sub-threshold -- and its diversity is
summarised by the exponential of the entropy of the type mix. For the SAE arm the data are split three ways
(60/20/20) so the concept assigned to a feature and the test of that feature's effect never use the same
sequences, and each selected feature gets three matched controls chosen on firing rate, activation magnitude
and a different top concept. Positive controls -- gradient-direction ablation, identity maps, adjacent-layer
maps -- are run to measure how sensitive the consequence test itself is.

## What counts as an explanation here

Not a mechanism and not a dictionary. The contribution is a **pair of guards with a reporting scheme**: a
structural criterion plus an independent consequence test, scored by NAR/PAR/CAR over a typed candidate
distribution. It is deliberately partial -- the author says the experiments show the divergence, not that
the proposed consequence tests are correct or complete. The predictive content is negative and specific:
knowing a guard passes tells you what it fails to rule out.

## How they judged success

NAR, PAR, CAR as defined above; consequence agreement on a paired, cluster-respecting test with a bootstrap
interval resampling arms and concept clusters; matched controls for every selected feature; positive controls
to measure the consequence test's own sensitivity; a "wrong-sign" rate for positive controls; CAR@K curves;
recall and precision on a suite whose correct answer is known by construction; three invariants asserted in
code (a reduction preserving everything scores exactly 1.000; a guard never ranks a null above the real
candidate; a structural score is always reported on held-out data); and a pre-committed analysis file with a
stated retraction condition for the SAE endpoint. Twenty-one engineering checks on cases with supplied
answers are reported as 21/21.

## What they found

The constant reduction -- mapping every state to zero -- satisfies dynamical closure on 124 of 129 external
chaotic systems at exactly zero closure error, while the observable-preservation test rejects it on all 129.
Adding the second guard costs nothing on real candidates in the constructed suite: closure alone accepts 47
of 72 nulls, the pair accepts 0 of 72 and still accepts 24 of 24 true subspaces (17 of 24 when the subspace
comes from the proposer). Transfer accepts 6 of 6 genuine transfers and rejects 6 of 6 broken-symmetry
controls; a missing charge is recovered at 1.192 against a withheld 1.200; five unobservable directions on
the lattice split into one gauge redundancy and four conserved symmetries only under a locality test. In
interpretability: linear CKA is unchanged by composing the fitted map with a random rotation (CKA stays at
the genuine 0.61 on Pythia and 0.65 on ESM-2 while R-squared falls to -0.96 and -0.64), so the descriptive
guard accepts 12 of 20 and 12 of 15 null evaluations while the intervention test rejects all of them and
accepts genuine correspondences in every configuration. For the SAEs, all 16 enrichment nulls are rejected,
yet only 0.45 of the 405 paired selected features are supported by the ablation test against 0.005 of
matched controls, a pooled difference of +0.45 (95% CI +0.29 to +0.58), positive in all four arms; a second,
injection-style intervention supports 0.65, and 0.30 are supported by neither.

## Limits and open problems they name

The null suites are finite and chosen by the author, so a low NAR does not establish anything about
unexamined nulls. The consequence tests have limited sensitivity and the author measures this rather than
asserting it: in the two Pythia-410M arms the gradient-direction positive control frequently produces the
wrong-sign effect (0.19 and 0.93 wrong-sign rates), so the consequence test cannot be validated there at all
and the 0.45 pooled figure is only partly usable. The physics proposers are linear and find no accepted
reduction on the external benchmark, so the positive side of L2 is demonstrated on constructed systems only.
Models are Pythia up to 410M and ESM-2 up to 150M. The prize-corpus motivation has a single annotator and
supports no claim. Several analysis choices were made after a first run's result was known -- the author lists
seven such revisions to the SAE pipeline -- and reports the original specification run and its numbers beside
the revised ones. An audit of a third party's tracker (SHAPE) came out inconclusive because the smaller
annotator model floor-effected, and is shipped as a reproducible script rather than as a finding.

## What we take from it

**A method and a warning.** The method: report a guard's *rejection* rate over a typed null suite and the
*agreement* rate of what it accepts with an independent consequence test, and never quote the first as
evidence for the second. This is the sharpest statement in the folder of run 1144's "checklist levels are not
nested" result, now generalised beyond checklists to guards. It also closes run 1145's mass-matched-null door
from the opposite direction: rather than asking whether the null arm is fair, ask whether *passing* the null
screen means anything at all, and here it demonstrably does not -- a guard with NAR = 0.00 leaves 55% of what
it accepts unsupported by the ablation test. Two mechanical rules for our own artefact.
(1) **Every screen we report is scored twice: once on a typed null suite by rejection, once on its accepted
set by an independent consequence test with matched controls, and the number quoted in the headline is the
consequence-agreement rate, not the null-rejection rate.** Pooling nulls into one rate hides which type a
guard is fragile to; the effective-type-count statistic is a cheap way to show the suite is not carried by one
construction.
(2) **Any metric that is a function of the two objects compared rather than of the map between them cannot
certify the map, and this includes held-out R-squared when the map is scored on the wrong claim.** Linear CKA
here is invariant to the correspondence entirely; the same invariance family shows up whenever our measure
marginalises over the thing we are claiming.
Also carried, as a reusable instrument: the three code-level invariants (preservation identity scores exactly
1.000; a guard never ranks a null above the real candidate; a structural score is reported held out), because
the author says each one caught a wrong guard that had plausible-looking numbers. And the `dysts` benchmark,
with the observation that its constant-reduction result survives under a one-direction cut, is a ready-made
external test for any reduced-description claim we make.

## Tags

unit: feature | whole-model | direction
form: probe | causal-abstraction | steering
method: probing | ablation | patching | other
eval: benchmark | faithfulness | human-rating | ablation | prediction/simulation
goal: evaluation-of-methods | understanding | science
