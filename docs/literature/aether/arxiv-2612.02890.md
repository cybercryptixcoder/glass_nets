# Statistical priors and dynamical constraints in the backward reconstruction of decaying turbulence

- **Key:** arxiv-2612.02890
- **Authors / organisation:** Yexiao He, Junhao Zhao, Bowei Tian, Ang Li (University of Maryland, College Park); Hongyi Ke, Qi Wang (San Diego State University)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02890
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Run a turbulent flow backwards in time: given the vorticity field at a late time, recover the field at an earlier time.
The authors point out that this inverse problem cannot be solved from the observation alone, for two reasons — viscosity wipes out small scales, and the nonlinear dynamics magnify perturbations of the energetic scales — so any reconstruction must supply information the observation does not carry.
Their question is not which of the two standard sources of that information is better, but where in spectral space each one actually acts, and what each one leaves wrong.
The larger goal is diagnostic: a test case small enough that the truth, the full forward map and its tangent map are all computable, so claims about "missing information" can be stated exactly instead of argued.
It is a physics paper that happens to be a clean specimen of an idea we care about — separating what a measurement determines from what a prior must invent.

## What they studied
Freely decaying two-dimensional turbulence on a 64x64 periodic grid, unforced, integrated with a vorticity formulation and a spectral viscous step.
Four thousand four hundred and ten training initial states, four hundred and ninety validation, one hundred test, split by initial state so no test state is seen during training; each state is advanced to nine horizons between T=0.2 and T=2.
Three estimators of the initial field: a U-Net trained on (observation, initial-state) pairs (roughly 1.8 million parameters, taking the scaled observation plus a channel encoding the horizon, averaged over five seeds); an adjoint-variational 4DVar with no background term; and a hybrid that starts from the network and preconditions its corrections.
The unit of analysis is the whole field — 4096 grid values — with the full tangent map of the forward map computed column by column (a 4096x4096 matrix by central differences).

## How they did it
They pose reconstruction as Bayesian inference and decompose the solution into a likelihood (which contains the Navier–Stokes equations and nothing else) and a prior (the distribution the training data was drawn from); each of the three estimators keeps a different subset of that decomposition, and the paper predicts each one's failure mode from which subset it keeps.
To know which directions of the initial state the observation can see at all, they assemble the tangent map at the true initial state and take its singular values, comparing them against the singular values of the viscous term alone as a control that isolates damping from amplification.
They run 4DVar without a prior under a control-variable transform that separates the first guess from the metric of the corrections, and vary both: first guess set to the observation, to the zero field, or to the network output; metric set to a velocity weight or to a spectral weight.
The hybrid's first guess is the network output and its weight is the square root of the mean enstrophy spectrum of the training initial states.
They separate the two ingredients by holding one fixed and sweeping the other, and they add an explicit background penalty toward the first guess at four strengths to test whether an explicit regulariser can substitute for the preconditioner.
As a reference ceiling they compute a linear-Gaussian estimator: the tangent map linearised about the truth plus a Gaussian prior with the climatological covariance, giving a posterior covariance whose trace is the expected squared error the observation permits at a stated observation noise.
Finally they build nine out-of-distribution families of thirty-two states each (spectral peak moved, amplitude scaled, vortex pairs superposed) and ask two things: how far accuracy degrades, and whether the terminal misfit — computable without the truth — flags the degraded cases, against a detector that looks only at the observation's own spectrum.

## What counts as an explanation here
A spectral decomposition of failure. The explanation is that the observation is blind along directions with small singular values, that the network's estimate is an approximation of the posterior mean and therefore does not reproduce the observation, and that the first guess supplies content along exactly the directions the likelihood leaves flat.
It is quantitative and predictive in a narrow, exact sense: given the singular value spectrum and the residual level, you can say which band of wavenumbers the observation determines and which must come from the prior — the paper measures the crossover to lie roughly between wavenumbers 12 and 16 at its residual level.
It also supplies a self-report: the terminal misfit is presented as a check that says whether the learned prior applies, without needing the truth.
Completeness is claimed only for this flow and regime; the authors state that the analysis is a twin experiment with an exact model and full-field observation, and they name the regimes where the balance would shift.

## How they judged success
Two numbers per reconstruction: the relative initial-state error against the known truth, and the relative terminal misfit — re-integrating the estimate forward and measuring how far it misses the observation.
The distinction matters: the first needs the truth and exists only in twin experiments; the second is available in any application, and the paper treats it as the practical diagnostic.
Comparisons are paired across the same one hundred test states, with means and one standard deviation; success at the ceiling is measured by distance to the linear-Gaussian reference error for two observation-noise levels and by the reference recomputed at the noise implied by the hybrid's own residual.
Controls include the zero field and a Wiener filter computed on the same statistics, a sweep over the preconditioning exponent, a sweep over the background-penalty strength, an iteration-budget control (four hundred versus two thousand), a phase-randomisation test that keeps the true spectrum but scrambles phases above a cutoff wavenumber, and the observation-only spectral detector for out-of-distribution states.
Noise is tested by adding Gaussian noise at five per cent of the root-mean-square vorticity to a subset.

## What they found
Alone, each estimator wins one criterion and loses the other.
The network's initial-state error stays under 0.7 but its forward-advanced estimate misses the observation by 5.6 per cent at the shortest horizon and 78 per cent at the longest; 4DVar keeps its residual to a few per cent at every horizon but its initial-state error exceeds 2 past T=0.8, i.e. it is further from the truth than the zero field.
Continuing 4DVar does not fix it: over two thousand iterations at T=1 the residual falls from 91 per cent to 0.4 per cent while the error climbs monotonically from 0.99 to 2.9 — a very clean picture of an optimisation walking away from the truth along a flat likelihood.
Changing only the starting point changes the answer by an order of magnitude (errors from 0.89 starting at the observation to 0.09 starting at the network output, all with residuals under half a per cent), which is the paper's central empirical claim: the first guess acts as a prior, not as a cure for non-convexity.
The singular values make the mechanism concrete: at T=1 about ninety per cent of directions have singular value below a hundredth, the count of these matches the viscous-term-only count to within about three per cent at every horizon, and the hundred strongest directions sit near the spectral peak; the modes above wavenumber 10.8 carry 71 per cent of 4DVar's squared error but under a fifth of a per cent of the true field's enstrophy.
The hybrid removes the trade-off at every horizon beyond the shortest: its error is lower than the network's by a factor of two to four and lower than 4DVar's by roughly ten, at a residual below either; after the same four hundred iterations the advantage already holds, so it is not an iteration-budget artefact.
It lands within a factor of two to three of the linear-Gaussian reference evaluated at the noise level implied by its own residual.
The ablation is the useful part: spectral preconditioning alone helps but still fails at long horizons; the network first guess alone with a velocity metric drifts away as iterations proceed; an explicit background penalty at any tested strength does not reach the hybrid; only first guess plus preconditioner works.
Out of distribution, the hybrid stops beating the network at long horizons and can end worse than the zero field, but the terminal misfit flags at least 84 per cent of states in every shifted family at a five per cent false-positive threshold, and it catches the mild spectral shifts that the observation-only detector misses.

## Limits and open problems they name
Twin experiments were run on full-field observations of a two-dimensional flow at a modest Reynolds number, with an exact model — every quantitative result is tied to that setting, and the dominance of viscosity in destroying small scales is specific to the low-Reynolds regime.
The hybrid still undershoots at the very smallest scales (it leaves the network's spectrum essentially unchanged there), and the authors suggest part of the remaining gap may lie in the band the observation still resolves but the preconditioning suppresses — i.e. a weight based on typical amplitude rather than on observability of each scale.
Sparse observations, model error and forcing would enlarge the set of consistent pasts and shift the balance further toward the prior; noise is tested only at one level and would also raise the residual floor, weakening mild-shift detection; in three-dimensional high-Reynolds turbulence the dynamical constraint may select a distribution rather than a state.
Whether posterior-sampling generative models can reproduce the observation without a dynamical correction is left explicitly open.

## What we take from it
Three things, all transferable to our setting.
**(a) The singular-value map as an observability budget.** This is the sharpest instrument in the folder for the question "how much of this internal state does this measurement actually determine?" It gives a per-direction number, it comes with a natural control (the damping-only spectrum), it predicts the error's location in weight space, and it is checked against a linear-Gaussian bound that says what no method could do better without more information. For us: before blaming a probe for missing a feature, compute the sensitivity map of the readout and see whether the feature is observable through it at all; error that lives along near-zero-singular-value directions is not a probe failure.
**(b) The prior/constraint division with a truth-free disagreement signal.** Prior decides what is typical; the constraint decides what is consistent with the datum; the residual of the constraint is what tells you the prior is wrong. This is the cleanest statement in the folder of a practical warning for any learned predictor: report the residual of the estimate, not only the error against the target you happened to have. If our predictor is a network, its residual on the forward consistency check is the only out-of-distribution alarm available when the truth is unknown.
**(c) The measured refutation of "add a term to the loss and it gets consistent."** Fine-tuning the network with a differentiable-solver penalty at the largest weight examined moved the terminal residual only from 49 to 32 per cent at the cost of a 17 per cent worse initial error — the mean estimator is structurally not mapped onto the observation, and a loss pulling toward the mean keeps it there. This is a precise, numeric version of a pattern this folder has collected qualitatively several times: an auxiliary term reshapes the trade-off curve, it does not move you off it.
Concretely for our predictive white-box model, the reusable protocol is: define the measurement, compute the sensitivity map, get the information-theoretic floor, report the residual alongside the error, and build the out-of-distribution detector from the residual rather than from the input spectrum.

## Tags
unit: whole-model
form: replacement-model
method: other
eval: prediction/simulation
goal: understanding
