# The Gelfand Width of the ReLU Atomic Norm Ball in L²

- **Key:** arxiv-2612.02485
- **Authors / organisation:** Tom Winckelman (sole author; affiliation not printed in the HTML build)
- **Date:** 2026-11-25
- **Link:** https://arxiv.org/abs/2612.02485
- **Kind:** paper (a short note; 19 KB of source, no experiments)
- **Read from:** full text (v1 HTML build; abstract, Sections 1-8 including every definition, lemma, theorem and corollary statement, the proofs of Lemma 4.1, Theorem 4.2 and Corollary 4.3, the discussion in Section 5, the conclusion and the generative-AI declaration; the reference bodies were read only as titles and authors)
- **Relevance to us:** 1 (background)

## What they wanted, and why

The note asks how few linear measurements of a function in a shallow ReLU network's natural function space can suffice before the function is unrecoverable, which is exactly the Gelfand width of the unit ball of the ReLU atomic norm in L² of the unit ball in R^d. Before it, the best upper bound was roughly the inverse fourth root of the measurement count (with or without a log factor) while a known lower bound sat at roughly one over the square root of that count, so a gap of a whole rate remained. Closing that gap is not bookkeeping: the Gelfand width is, in the author's framing, the smallest error any recovery procedure with that many linear measurements could promise even for a correctly specified model with clean data, so it is the floor under every sample-complexity and approximation claim made for shallow ReLU classes.

## What they studied

The unit ball B_ReLU of the ReLU atomic norm: the gauge of the convex hull of every one-hidden-unit function with unit-norm weight vector and bias at most one in absolute value, taken as a subset of L² of the unit Euclidean ball with uniform measure in R^d. The measurements are bounded linear functionals and the parameter is the number of them. No trained network, no data, no parameter estimate — the object is a function class and a linear-measurement operator.

## How they did it

The argument is a chain of general results rather than a computation specific to ReLU. First, a lemma: for a bounded star-shaped set with a finite fixed-point quantity (the level where the Gaussian width of the set intersected with a ball drops below a constant times the radius), finite-dimensional subspaces approximate the set arbitrarily well. Second, a theorem extending a classical sufficient condition for the width to be bounded by that fixed-point level from finite dimensions and convex bodies to any separable Hilbert space and any bounded star-shaped set. Third, a corollary that turns any dyadic-entropy-number rate faster than an inverse square root into a width rate, via Dudley's inequality and a closed-form constant. They then cite a prior entropy-number bound for the ReLU ball and plug it into the corollary; the whole computation of the target rate is therefore a substitution, and the author says as much.

## What counts as an explanation here

An exact rate: the width is squeezed between a matching upper bound and an existing lower bound at the same exponent, which varies with the input dimension d. The form is a worst-case bound over a function class, with a proof that a Gaussian random measurement matrix achieves the rate. It is not a description of anything and predicts nothing about any particular network's behaviour; what it predicts is the order at which any recovery from that many linear measurements must fail for some member of the class.

## How they judged success

By the sharpness of the exponent: an upper bound equalling the previously established lower bound, up to a constant depending only on d. Several controls are built into the proof rather than run: the finite-dimensional result is recovered as a special case; a known degenerate example shows that dropping convexity can make the width strictly smaller than the width of the convex hull, so the star-shaped hypothesis is not decoration; and the rate's coincidence with the optimal approximation rate of width-m ReLU networks is stated and explained by an inequality in which the approximation error is at most twice the width.

## What they found

The width is of order m to the minus (one half plus three over 2d), which matches the lower bound, so the exponent is settled. As d grows the exponent tends to one half — the generic rate — and the excess three over 2d shrinks; for small d the correction is large. Prior bounds at inverse fourth-root or inverse three-over-2d fail to match for any d, and the author notes that a stronger estimate of Shannon-type sampling numbers published very recently does not translate directly because it is not obviously a bounded linear functional on L². The method also yields, for dictionaries with polynomial covering numbers and an approximation exponent above one half, that the width decays at that same exponent up to logarithmic terms.

## Limits and open problems they name

This is a note assembled from a bound in one prior paper and a proof technique in another; the ReLU-specific input is a single cited entropy estimate, and the corollary's constants (which blow up as the exponent approaches one half) are not optimised. Two alternative derivations of the main theorem were found by an AI tool after the author's own argument was complete — the author says the alternative routes are less general and simpler — and Lemma 4.1 itself originated from the same tool; all of it is disclosed in a dedicated declaration rather than buried. The author names as future work other normalisations of the dictionary and other domains, and the Gelfand widths of a specific star-shaped set introduced for deep networks, for which no result is given.

## What we take from it

A measure and a discipline, not a method. (1) The width gives a principled way to speak about a whole function class instead of one trained sample — how many separate readings the class needs before its members stop being distinguishable — and that number needs no training to compute. (2) A reusable two-line formula: an entropy rate at an exponent above one half yields a recovery floor at that same exponent, up to an explicit constant; when we quote any entropy or covering count of a set of internal states or of a hypothesis class, the concurrency of that count with an unrecoverability rate is now a citable implication rather than an analogy. (3) The warning that matters most for us: the ceiling the width describes applies to *linear* measurements. A probe whose readings are nonlinear functions of the object is not bounded by it, so a probe that beats a width-derived floor is not a contradiction — it is evidence that the probe sees the object through a different kind of measurement, and that distinction should be stated whenever a linear method is defended or criticised by a width argument. (4) Confirmed only on paper: this note is a proof, and nothing here was measured.

## Tags

unit: whole-model (function class; weights not read)
form: description (a worst-case linear-measurement floor)
method: other (atomic-norm geometry, Gaussian-width / entropy-number machinery)
eval: prediction/simulation (rate against a matching lower bound; no experiment)
goal: understanding
