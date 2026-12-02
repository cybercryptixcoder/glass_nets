# Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks

- **Key:** arxiv-2612.02304
- **Authors / organisation:** Wang Xiang, Saptarshi Chakraborty (Department of Statistics, University of Michigan)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02304
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML, the only build; abstract, S1 Introduction, S2.1-S2.2 problem setting, data model and Assumptions 1-4, S3.1 Theorem 1, S3.2 proof sketch, S4 Experiments, S5 Conclusion, the AI-use and reproducibility statements, Appendix A.1 setup, A.2 ablations, A.3 one-at-a-time violations with Table 1, A.4 weight sharing with Table 2, Appendix D.3 Proposition 1, and Appendix G.4 Proposition 5; Appendices B, C, D.1-D.2, E, F and G.1-G.3 at statement level; References as structure only; Figures 1-9 via captions and restating prose, no value off a plotted point)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The field has a quantitative account of how a small-initialised fully connected network first turns its neurons toward
the data and only then grows their norms to fit it — the "align, then fit" picture. For convolutional nets only
scalar bookkeeping exists: prior work tracks each filter's coefficient along the signal direction and along each noise
patch, which tells you whether overfitting is benign but says nothing about *which way a filter points, when it gets
there, or which filters take part*. The authors want that missing object — a theorem about filter **directions** under
gradient flow in a convolutional architecture — because the direction is what decides which patches a filter will
activate, and a description of directions is the closest thing to a causal account of what a trained filter is for.

## What they studied

A two-layer ReLU convolutional network with one shared filter bank of width h and **sum-pooling** over patch positions,
so each input is a matrix of P patches in dimension D and every filter sees every position with the same weights. Data
come from a signal–noise patch model: one class-carrying patch and P−1 noise patches per input, with the signal patches
of the two classes confined to two narrow cones whose axes are nearly antipodal. The unit of analysis is a **single
filter's direction**, summarised by one scalar — its cosine with a common axis — and the quantities derived from it
(the signed activation field: the label-signed sum of the patches a filter switches on). Balanced small initialization,
trained with the exponential or logistic loss under gradient flow, with the ReLU's non-differentiability handled as a
differential inclusion rather than by a fixed derivative at zero.

## How they did it

They fix the data by assumption rather than by distribution. After signing every patch by its label, the two cones fold
onto one side of the sphere, and a single direction bisects them; every signed signal patch then lies within a stated
angle of that axis, and the angle is bounded. Under this geometry the sum of any subset of signed signal patches has a
positive projection on the axis, so every activated signal patch pulls a filter the same way — the self-reinforcing
"push toward the others" effect that the whole proof rests on. Noise patches are required to be orthogonal to the signal
subspace, which splits each filter's signed activation field exactly into a signal part and a noise part; since the
noise part lives in a subspace the signal never occupies, the noise can only enter any argument through **one scalar**,
the largest norm of a signed noise sum that a single direction can switch on. The proof then shows three things: that
on an initial window of time the network output stays small enough that each filter's direction obeys a clean approximate
flow; that its cosine with the axis has an explicit positive lower rate in every region of the sphere, including
directions nearly orthogonal to the axis where only a single patch pushes; and that this rate, integrated through a
potential function that rescales time, lands the cosine above a prescribed value by an explicit time. After that, exact
identities take over: once a filter is inside its class's signal cone it never leaves, its component along the axis can
only grow, and a lower bound on the velocity along the axis alone gives a squared-loss-like decay. The power-of-two
condition on how small the initialization must be is not free — alignment must finish before the linear-approximation
window closes, which pins the scale. Empirically they run a synthetic base configuration and one-parameter sweeps, then
a one-at-a-time violation of each assumption, then a four-architecture comparison that holds the data fixed, and
finally a real-data replication on two MNIST digits with no signal patch designated.

## What counts as an explanation here

A **causal-mechanism theorem**: for a stated data geometry and a stated initialization regime, it names the quantity
that decides a filter's fate, gives the direction it moves, and gives an explicit deadline. It is fully predictive
about the early phase (which filters align, toward which axis, by when) and explicitly not predictive about the end
state — it says nothing about test error, about how much of the class a filter ends up weighting, or about what the
learned function computes. The explanation is about the *trajectory of a direction*, not about a feature, a circuit or
a prediction.

## How they judged success

No benchmark and no comparative metric; success is a proved rate plus a curve. The theorems carry explicit bounds on the
initialization scale, an explicit alignment deadline, and an explicit loss-rate constant. The experiments read mean
alignment of "live" filters (those that activate a signal patch at the end of training) against iteration count,
marking the first iteration at which every such filter sits inside its class cone while the loss is still at its initial
value, and the first iteration at which the aligned masses cross a fixed threshold. The one-at-a-time table reports, for
each violated assumption, the factor by which the constrained quantity exceeds its threshold on the realised data and
the mean alignment at the onset of fitting. The architecture table reports alignment at onset and the iteration at which
fitting begins, medians over three seeds.

## What they found

In the base synthetic configuration the two phases appear as distinct landmarks: at the first landmark almost every
filter that activates a signal patch lies inside its class cone while the loss is still at its initial value, and only
after the second landmark does the loss start to fall. Alignment in the base run arrives far earlier than the theorem's
worst-case deadline predicts, and the reference configuration of the violation study misses one of the theorem's
initialization bounds by roughly two orders of magnitude and still aligns about seventeen times earlier than the bound.
The violation study is the more interesting half: exceeding the cone-width condition almost tenfold, using isotropic
noise instead of orthogonal noise, breaking the second signal-to-noise condition by a factor between six and twenty-seven,
and using an unbalanced initialization all leave near-perfect alignment at the onset of fitting, while the two things
that destroy it are an initialization scale at the upper end and noise whose magnitude approaches the class signal mass.
The architecture comparison finds that **weight sharing**, not patchwise activation, is what produces the phenomenon: the
two shared-filter networks are indistinguishable from each other, while the two position-specific networks align more
slowly, begin fitting about twice as late, and align worse. On MNIST digits all filters reach the axis well before the
loss moves, and the alignment then **recedes slowly** during fitting, which the authors attribute to the model fitting
the examples it has not yet fit. They also give a small three-dimensional counterexample showing that the natural
implementation choice — pinning the ReLU's derivative at zero to a single value — admits no absolutely continuous
solution past some finite time, even though all assumptions hold and the neuron is exactly the one the theorem is about.

## Limits and open problems they name

The bound on the time to start fitting is exponential in a term that vanishes only in the noise-free, zero-cone-width
case, and the authors say the exponent comes from a crude bound on the total mass of a class of filters rather than from
any mechanism that slows the dynamics. Final convergence needs exact noise–signal orthogonality, while the early phase
tolerates leakage. The cone-width condition and the second signal-to-noise condition are called restrictive, and the
second becomes harder to satisfy as the sample grows because it compares a global noise scalar against a single patch —
both are stated as costs of a worst-case instantaneous bound, not as facts about the phenomenon. The one-way switching
of signal activations relies on sum-pooling, so max-pooling and deeper convolutional networks are open, and with another
nonlinear layer the first step that breaks is the balancedness identity. There is no test-error statement.

## What we take from it

- **Framing:** a claimed mechanism should come with a *deadline* and a *direction*, not only a terminal state. "The readout
  depends on the feature" is the weak form; "this unit is driven toward this axis by this time when this scalar is below
  this threshold" is the form a white-box model needs, because it is checkable at a checkpoint.
- **Method — collapse the noise to one scalar.** Because the noise subspace is orthogonal to the signal subspace, the
  entire noise contribution to a filter's trajectory enters through a single supremum, and the theorem holds for *any*
  noise satisfying one inequality — no distributional assumption. That is a template for us: whenever an analysis
  needs a nuisance term, look for an orthogonal decomposition that makes the nuisance a single measurable supremum, then
  state the theorem for that number and let the distributional lemma only bound it.
- **Warning — assumptions that the proof needs are not assumptions the phenomenon needs.** Four of the conditions can be
  violated by factors from six to twenty-seven with no visible effect, while two others kill the effect outright. The
  authors name this difference explicitly ("requirements of the proof rather than of the dynamics") and they get it by
  starting from a configuration that satisfies everything and violating **one condition at a time**.
- **Warning — the well-implemented thing can be the thing with no solution.** The counterexample exists precisely
  because a fixed derivative convention at the kink is dropped in favour of the minimal-norm choice; the object they
  analyse is the one that survives. Our own sweeps root-hide small conventions of exactly this kind, and the paper gives
  a clean reason to prefer the set-valued convention (it is the limit of smooth flows, and it provably has global
  solutions) instead of just a fallback when an implementation crashes.

## Tags

unit: weights | form: causal-abstraction | method: other (gradient-flow analysis of a convolutional architecture) | eval: prediction/simulation (theoretical bounds checked against measured iteration landmarks) | goal: understanding
