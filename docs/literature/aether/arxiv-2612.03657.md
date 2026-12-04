# Certified Inverse Feature Attribution

- **Key:** arxiv-2612.03657
- **Authors / organisation:** Yannick Vogt, Kiana Farhadyar, Iman Nematollahi, Ilka Diester, Gabriel Kalweit, Maria Kalweit; University of Freiburg, the Collaborative Research Institute Intelligent Oncology (Freiburg), IMBIT/BrainLinks-BrainTools, the Bernstein Center Freiburg and the Optophysiology group, Faculty of Biology, Freiburg. Vogt and Farhadyar share first authorship.
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03657
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Inverse reinforcement learning recovers a reward from demonstrations, and feature-attribution methods then report which features drove the demonstrated behaviour. The authors point out that this chain has a gap: many reward functions fit the same demonstrations and can disagree about the sign of a feature's effect, so an explanation of one recovered reward describes a solver's arbitrary choice rather than the agent behind the data. Their target is an explanation that is honest about that set — one that says which attribution directions the data actually determine, proves those signs, and refuses to print a sign it cannot prove. The larger goal is an explanation of behaviour that a scientist can quote as a finding rather than as a fit.

## What they studied

Tabular Markov decision processes with finite states and actions, known transition probabilities and a discount factor. The expert is assumed stationary and Boltzmann-rational at some positive temperature, with a reward that depends on the state only. The unit of analysis is a *feature attribution* — one number per (state, feature) for value, and one per (state, feature, action pair) for decision — built by projecting the recovered value function onto an additive model with one term per finite-valued feature. There is no neural network anywhere in the paper.

## How they did it

1. Invert the Boltzmann expert the way Inverse Action-Value Iteration does, but relative to one reference action per state (the most often demonstrated one), which turns the inverse condition into a linear system: the vector of demonstrated advantages equals a known advantage operator times the vector of optimal state values.
2. Solve that system by minimum-norm generalised least squares, using pseudo-count smoothing for the action frequency estimates and a delta-method covariance.
3. Project the fitted values onto an additive model over a feature catalogue fixed before sampling, and read each feature's credit off the projection. They note the attributions are Shapley values of an interventional game under the product of the feature marginals.
4. Test identification by rank: an attribution is determined by the data if and only if its linear functional lies in the row space of the advantage operator, restricted to visited state-action pairs. Unjustified directions can be scaled to either sign, so they are genuinely undetermined.
5. Certify by intervals: a Beta-mixture likelihood-ratio statistic, run over the action counts, gives an anytime-valid confidence sequence for every action probability at once, via a union bound over all pairs. Pairing one action's lower bound against the reference's upper gives an interval per advantage; the attribution interval is the range of the linear functional over the polytope defined by those inequalities.
6. Certify a sign when the interval excludes zero; declare the whole model falsified when the polytope is empty; leave the sign unreported otherwise. Because far-apart value functions are coupled through the same polytope, the intervals tighten relative to bounding each advantage on its own.
7. Evaluate against a likelihood baseline and maximum-entropy IRL, all explained through the same additive model on the same demonstrations and query states.

## What counts as an explanation here

A *certified sign*, not a number and not a direction in the vector space of the model. For a named feature at a named state (or for a named action pair), the paper reports that the attribution is provably positive, provably negative, or undetermined, with a simultaneous confidence level. It is deliberately partial: the identification test decides which attributions are even askable, and the certificate abstains on the rest. Its prediction is a qualitative one — "this feature pushes value this way at this state" — and it is relative to the chosen features, state catalogue and additive model. The authors state plainly that a certified sign is a property of *that* attribution, not a causal effect of the feature's presence on behaviour.

## How they judged success

Relative error of value attributions to the true ones under the same additive model; the share of signs certified over the share that are non-trivial by construction; and the count of wrong certifications, which is the quantity that matters. Important controls: all runs report whether every attribution interval contained the true attribution, which is the coverage event the theory promises; a per-advantage baseline that uses the same bounds without the inverse constraints isolates the coupling gain; maximum-entropy IRL isolates the effect of assuming the wrong expert; each instance is run with three seeds for the demonstrations and twenty randomly drawn query states at a fixed confidence level; and a placebo-port arm in the animal experiment, which is the cleanest control in the paper.

## What they found

Across 240 tabular environments from twelve families, the method proved the sign of 41,272 out of 225,600 feature attributions and not one of them was wrong; every attribution interval covered the true attribution. When abstention is switched off, the likelihood baseline gets up to thirteen percent of attributions the wrong sign at the smaller sample and maximum-entropy IRL to as much as forty-three percent. Coupling through the shared value vector narrows intervals by as much as forty-six percent against bounding each advantage separately. Adding five percent uniform noise to the transition probabilities drops coverage only slightly (to within a percentage point of full) and none of the 5,920 signs certified there was wrong. Certified shares rise with more demonstrations but vary widely by family: the controlled additive and factored families certify most heavily at the larger sample, while two families with rare actions (a lava-gap task and an eight-by-eight frozen-lake grid) certify almost nothing. As a sanity check, their own additive model fitted to the true values explains the great majority of variance in ten of twelve families, and the two misses are attributed by the authors to feature interactions or state information the additive form cannot represent. In the animal experiment (mice in a sixty-junction binary-tree labyrinth, water-restricted and unrestricted cohorts) the method certifies that water distance drives movement toward the port before first arrival, certifies nothing about water distance afterwards, and a placebo port at another dead end certifies none of those contrasts.

## Limits and open problems they name

The guarantees need known dynamics and a stationary expert with a state-only reward; the extensions they propose are instead dynamics that must be estimated, experts whose policy drifts over time, and a deep inverse Q-learning variant. The additive model is a strong restriction, and the paper's own goodness-of-fit table shows where it fails — the attributions are then attributions of a bad model, and a certificate only guarantees they are the right numbers for *that* model. Certificates are per attribution, not per input behaviour, and the animal analysis assumes one stationary policy per cohort and per phase, pooled over animals. They also concede that reported numbers are means over instances at fixed settings, with no interval on the certification rate itself.

## What we take from it

A method and a framing, and the sharpest one in the folder so far: **attribution with abstention**. The quantity to copy is not the attribution formula — it is the rank test that says which attributions are identifiable at all, plus the polytope range that says whether the data pin the sign. For our probe work this maps directly: an internal direction is only worth reporting if a linear functional on it is identified by the visited rows, and a sign is only worth reporting if the feasible set excludes its opposite. The coupling detail is also reusable: intervals computed over the whole jointly constrained set are tighter than the ones you get by bounding each term in isolation, so the shared constraint is information, not a nuisance. The falsification branch is a bonus we should copy — an empty feasible set is a rejection of the assumed expert model, which is a test result produced as a by-product of explanation.

## Tags

unit: feature
form: probe
method: probing
eval: faithfulness
goal: understanding
