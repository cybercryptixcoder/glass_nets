# ALPS: Annealed Local Penalties for Efficient Sobolev Regularization on Implicit Neural Representations

- **Key:** arxiv-2612.02038
- **Authors / organisation:** Richard F. M. Lim, Jeová Farias Sales Rocha Neto (Bowdoin College; addresses printed in the author block, no department named)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02038
- **Kind:** paper (14 pages, 10 figures; the workshop submission is stated on the abstract page, not in the build)
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

An implicit neural representation stores a signal in the weights of a coordinate network, so it can be evaluated between the points it was fitted on — which is the whole point, and also the danger: trained to convergence on a noisy signal, the network fits the noise and its between-point output is worthless. The classical defence is a Sobolev penalty on the input gradient, whose exact form needs a derivative of a derivative through the graph. Cheaper approximations exist that read a finite perturbation of the input, but they fix the perturbation scale, so they act as a fixed low-pass filter from the first step and smooth away real detail before the network has learned anything. The paper asks whether the scale of the perturbation can be scheduled — coarse first, fine later — so that a cheap penalty is nearly free early and only bites once the network would otherwise start fitting noise.

## What they studied

Reflectance-like image signals only: three images (one grey, two colour) each downsampled by four to a training lattice of 128 or 128 by 85, fitted by a SIREN (three sine layers of width 256 plus a linear output layer) under Gaussian label noise, Poisson label noise, coordinate jitter, and no noise. The unit of analysis is the whole network's input-gradient field over the image domain — the Dirichlet energy — not any neuron, feature or head.

## How they did it

At each training step they draw anchors uniformly over the domain, place a small cloud of points around each anchor (a Gaussian with standard deviation σ), evaluate the network at those points only, and take the sample variance of its outputs within each cloud, divided by σ² and by the cloud's per-coordinate variance. That scaled variance is an unbiased estimate of a cluster-covariance-weighted squared gradient at the anchor, and it costs only forward passes and the same single backward pass the data loss already needs. The scale σ is annealed as a cosine in log σ from roughly half the image width down to well below a pixel spacing over the first thousand of eight thousand full-batch steps, then held. They compare against the unregularised network, an exact autograd gradient penalty at three strengths on a 5 percent pixel batch, and — the control that matters — the identical variance penalty with σ held at its final small value from the first step, which isolates the annealing from the penalty. Every setting is run with ten seeds, scored by peak signal-to-noise ratio against the clean image at three resolutions.

## What counts as an explanation here

Not an explanation of a network's computation; the theoretical content is a consistency statement about the estimator. They prove that as the cloud shrinks, the normalised variance converges uniformly on compact sets of anchors to the gradient contracted with the cloud's covariance, and in expectation to a covariance-weighted Dirichlet energy, for any anchor distribution and any cloud law with finite second moment. The understanding on offer is "this cheap statistic is the quantity the expensive penalty computes, in the limit, with a schedulable bias" — a statement about a measurement, and it predicts the direction and rate of the bias but nothing about the behaviour of a particular trained network.

## How they judged success

Peak signal-to-noise ratio in decibels against the clean image, measured at the training resolution and at the two upsampled resolutions; mean and standard deviation over ten seeds; repeated-measures ANOVA over seeds followed by Tukey's honest-significant-difference test; a marker for every method not significantly different from the best in its row. Two epochs are reported for each run — the final epoch, and the best epoch chosen by the training-resolution score, which stands in for oracle early stopping. Full per-image tables are in an appendix, so every claim can be checked at every resolution.

## What they found

On the parrot at four times the training resolution, the final epoch of the annealed penalty is 3.3 to 5.4 dB above the unregularised network and 0.1 to 1.1 dB above the best autograd penalty, while its best epoch lands within 0.03 to 0.58 dB of the oracle-stopped unregularised peak and is statistically indistinguishable from it under Poisson noise on two of the three images. Against the fixed-small-scale control the final epochs tie to within 0.06 dB and are never significantly different, but the best epoch of the annealed version is up to 0.8 dB higher — the annealing buys the early fit, not the final one. The cost is visible in the noise-free column: at the strength chosen for noisy data the penalised variants finish 2.6 to 3.0 dB below the unregularised fit, and the autograd penalties lose far more there (the − 2 strength falls from 57.92 to 17.88 at the training resolution).

## Limits and open problems they name

One architecture, three images, one strength, one instantiation of the sampling scheme (uniform anchors, isotropic Gaussian clouds); no timing or memory measurement, so the "cheap" claim is argued from the shape of the computation rather than measured; clusters that fall outside the domain are not accounted for; the convergence proof needs a continuously differentiable network, which excludes rectified-linear ones; and a first-order penalty smooths edges where a total-variation penalty would not. They suggest the obvious next step themselves — a cloud whose covariance depends on the anchor, narrow across an edge and wide along it — which would turn the penalty into an anisotropic one.

## What we take from it

Three things. (1) **A tilting schedule for an inexact readout.** Their exact quantity and their cheap quantity differ, and instead of accepting the gap they shrink it along a schedule, and then show with a matched fixed-scale control that the schedule — not the estimator — is what buys the early behaviour. This is the shape any cheap probe we adopt needs if it has a bias we cannot remove: anneal the bias, and prove the annealing is what moved. (2) **A cost argument that is structural, not measured, and is labelled as such.** The claim that forward-only evaluations avoid the second backward pass is an argument about the computational graph, and they say outright they did not benchmark. We should state which of our cost claims are ledger arithmetic and which are measurements. (3) **A proof that a local statistic estimates a global one, with the error named.** The appendix gives a remainder bound that is a modulus of continuity times the radius — useful as a template for how to say that a local probe we run is an estimate of a global quantity, and how large its error can be at a stated radius. It is not a result about what a network computes: no unit is opened and nothing is predicted about an intervention.

## Tags

unit: whole-model
form: description
method: weight-analysis
eval: benchmark
goal: understanding
