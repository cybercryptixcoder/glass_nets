# Learned Handed Frames for Chirality-Aware Equivariant Molecular Diffusion

- **Key:** arxiv-2612.02346
- **Authors / organisation:** Chengyi Zhang, Xuanxi Zhang, Weizhou Wang (affiliation not given in the HTML build; equal-contribution and corresponding-author notes only)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02346
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML, the only build; abstract, S1 Introduction, S2 Related Work, S3.1-S3.2 on diffusion objectives and symmetry, S4.1-S4.3 with the frame encoder, the frame-conditioned training objective and the identity-frame sampling theorem, S5.1-S5.2 with the Chignolin, QM9 and GEOM-Drugs experiments, S6 Discussion with Limitations, S7 Conclusion, and Appendices A on symmetry guarantees with Lemma 1 and Proposition 1, B on the linear-time encoder, C on frame degeneracy, D as a list of hyperparameter tables, E.1-E.4 on training, F on the Chignolin evaluators and G on the QM9 and GEOM-Drugs evaluators; Tables 1, 2 and 3 read cell by cell, and Tables 4-7 read as setting lists rather than cell by cell; Figures 1 and 2 via captions only; the References block read as structure only)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Equivariant diffusion models for 3D molecules are built to ignore orientation, which is what makes them
good at bond geometry and bad at two specific things: the relative configuration of stereocentres
spread across a molecule, and the enantiomeric ratio, since a reflection-symmetric generator with a
reflection-symmetric input cannot produce a mixture richer in one handedness than the other. The
authors want a way to let a standard equivariant denoiser depend on handedness without touching the
backbone, its edges or its diffusion objective. The larger target is the general one of making a
symmetry constraint *conditional* rather than global: keep the invariance you actually want, and
remove the one you do not.

## What they studied
Five equivariant backbones on a ten-residue peptide (a Chignolin variant, 93 heavy atoms, nine
non-glycine alpha-carbon stereocentres), plus EDM and JODO generators on QM9 and GEOM-Drugs. The unit
of analysis is a **learned right-handed orthonormal frame**: three ordered auxiliary nodes attached to
every atom, whose coordinates are the rows of the frame matrix. Not a neuron, not a direction read off
the model, and not a probe — the frame is an input the model is trained to compute from clean geometry
and to condition on, so it is best read as a *learned coordinate system with a sign*.

## How they did it
A small equivariant encoder maps the clean conformation and atom attributes to two vectors, which are
Gram-Schmidt orthogonalised and completed by a cross product into a right-handed basis; the whole
encoder is linear in atom count. During training the three frame nodes are appended to the graph,
connected to every atom in both directions and to each other, with four role channels that mark atoms
versus frame axes; the backbone's own target, schedule and weighting are kept. The encoder sees the
*clean* conformation while the backbone sees the noisy one, and both are optimised jointly through the
frame. At generation the frame is pinned to the identity, the encoder is never run, and the base
sampler is used unchanged — so sampling costs three extra nodes and a matched number of extra edges.
For Chignolin they take MD snapshots of the all-L peptide, reflect 30% of them into the D enantiomer
to give a 70:30 ratio, and measure what comes out. The control that carries the argument is
"Base + edges": the same backbone with the same number of extra directed edges added between *atoms*,
so that any gain from the extra message passing is priced separately from the gain from the frame.

## What counts as an explanation here
A **conditioning object with a theorem attached**: the frame is the mechanism, the claim is that
fixing it to the identity at sampling time does not bias the output distribution for any
rotation-invariant observable, and the proof chains three facts — the encoder is rotation-equivariant,
so the frame of a rotation-invariant dataset is Haar-distributed; rotating the event "frame equals
identity" maps it to "frame equals that rotation" while preserving the data law; hence an
identity-frame sample rotated by an independent Haar draw has the data distribution. It is partial in
the sense that it is a guarantee about coordinates conditional on fixed atom attributes and assumes an
exact reverse process, but it is a genuine predictive statement about the sampler, not a description
of a representation.

## How they judged success
Three primary measures on Chignolin: the **homochiral fraction** (all nine stereocentres share one
configuration, with a per-residue normalised chiral volume and a well-definedness threshold), the
**L:D ratio among homochiral samples** against the 70:30 target, and **geometric validity** (bond
lengths and angles against native medians, steric clashes against van der Waals radii, ring and
peptide-planarity limits, and a chiral-volume floor at every stereocentre). 10,000 generated samples
per run, matched optimisation and diffusion hyperparameters within a backbone, and the edge-matched
control above for every backbone. On QM9 and GEOM-Drugs the measures are the standard set — atom and
molecule stability, validity, valid-and-connected, valid-and-unique, and bond/angle/dihedral
maximum-mean-discrepancy — with the important caveat that LHF-JODO is compared against both the
published JODO and a reproduction of it.

## What they found
Against the edge-matched control, the frame helps every backbone, and on EGNN it dominates: the
homochiral fraction moves from 45.63% to 85.20% and validity from 11.99% to 70.27%. The other four
gain less because they start higher — PaiNN 85.28% to 89.63% homochiral and 87.56% to 93.45% valid,
Ewald PaiNN 85.75% to 89.40% and 88.13% to 93.26%, Equiformer V1 76.62% to 79.48% and 46.16% to
89.07%, and Equiformer V3 78.37% to 85.42% and 48.29% to 90.65%. Equiformer V3 already permits
reflection-sensitive predictions, which is why the authors treat its gain as evidence that the frame
is doing more than enabling a non-racemic mixture. Every LHF model lands in the 67.3-70.6% range for
the L share of homochiral samples against a 70% target, while the reflection-equivariant baselines sit
near 50%. On QM9 and GEOM-Drugs the results are mixed and small: LHF-EDM has 82.27% molecule stability
against 81.7% published and better geometry discrepancies but slightly worse atom stability (98.47
against 98.6); LHF-JODO beats the published JODO on molecule stability (99.23 against 98.8) and on
dihedral discrepancy (2.55 against 6.29, both in units of 1e-4) while worse on bond and angle; and on GEOM-Drugs
LHF-JODO beats the *reproduced* baseline on validity (88.60% to 91.15% on generated graphs, 3.87% to
10.68% on coordinate-inferred graphs) while *raising* dihedral discrepancy from 4.68 to 8.24, again in
units of 1e-4.

## Limits and open problems they name
The identity-frame guarantee assumes non-degenerate frames, independence of the terminal noise from
the frame, and an exact reverse process; finite schedules and learned samplers break the last two. The
Chignolin setting is one constructed mixture of one peptide, and the enantiomeric-ratio estimate
conditions on homochirality — heterochiral samples are excluded from the ratio, not scored. Most
importantly the authors state that the current comparison establishes LHF *as a whole* and that
isolating frame learning, the chirality information, and the extra information exchange needs further
ablations. The frame can degenerate: a deterministic equivariant frame cannot exist at a conformation
with a non-trivial rotational stabiliser, and the appendix records that about 0.08% of frames were
flagged in the QM9 run for LHF-EDM.

## What we take from it
- **A method: make the symmetry you do not want conditional, and price the conditioning.** The
  frame is removed from the generator and re-attached as an input; the generator keeps its
  equivariance under *joint* rotations of atoms and frame. This is the cleanest shape in the folder
  for "the invariance was the bug, but it was also the regulariser", because the model falls back to
  its equivariant backbone when the frame is uninformative.
- **A measure: the identity-frame guarantee is an eval design.** If sampling with a fixed frame is
  provably distribution-preserving for rotation-invariant observables, then a model that *changes*
  an invariant observable under frame choice is broken, and that is a cheap check we can run on any
  conditioning object.
- **A control to copy: matching the added compute, not just the baseline.** "Base + edges" adds the
  same number of extra messages without the frame, and single-handedly explains about half of EGNN's
  homochirality gain (3.39% to 45.63%) and all of the small PaiNN gap (84.14% to 85.28%). Any claim
  that a newly injected object helps must be reported against an object-free control matched on
  parameter, edge or token budget.
- **A warning: a conditioned input at training and a constant at inference is a train-test asymmetry
  the theorem has to pay for.** Here it is paid, with a Haar argument. Where we use the same trick —
  a probe trained on a rich context and deployed with a null context — the analogous argument is the
  only thing between the design and a silent distribution shift.
- **A warning about evaluator asymmetry:** on GEOM-Drugs the LHF-JODO comparison to JODO (published)
  is not the same comparison as to JODO (reproduced), and the dihedral discrepancy moves in opposite
  directions in the two. Both are printed, which is the right handling; the entry does not choose one.

## Tags
unit: feature
form: steering
method: other
eval: downstream-task
goal: understanding
