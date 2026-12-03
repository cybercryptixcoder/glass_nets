# Certified Inverse Feature Attribution

- **Key:** arxiv-2612.03657
- **Authors / organisation:** Yannick Vogt, Kiana Farhadyar, Iman Nematollahi, Ilka Diester, Gabriel Kalweit, Maria Kalweit (University of Freiburg; Collaborative Research Institute Intelligent Oncology (CRIION); IMBIT / BrainLinks-BrainTools; Bernstein Center Freiburg; Optophysiology). Vogt and Farhadyar equal contribution.
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03657
- **Kind:** paper
- **Read from:** full text (v1 HTML build, 6 pages, submitted to ESANN 2027)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

When a reward function is recovered from demonstrations and then explained, the explanation belongs to the particular solver's choice of reward, not to the agent being studied: several rewards fit the same demonstrations and can disagree on the direction of a feature's effect. The authors want an explanation that is a statement about all rewards compatible with the data, not about one fit. Their second concern is statistical: even an attribution the data determine perfectly is estimated from finitely many trajectories, so a wrong sign and a right one look alike without an interval. The paper is therefore a certification-and-abstention paper rather than an attribution method — it asks which signs the data pin down, and refuses to answer the rest. It sits inside a larger effort to make explanations auditable rather than persuasive.

## What they studied

Tabular Markov decision processes with known dynamics, finite state and action sets, and a stationary Boltzmann-rational expert with state-only reward and unknown temperature. The unit of analysis is a **feature attribution** — an additive-model credit assigned to a value function, expressed both as a state's value and as the advantage of one action over a per-state reference action — relative to a fixed feature catalogue, a reference (uniform) distribution over a state catalogue, and an additive model. 240 environments from twelve tabular families (Objectworld, MiniGrid-style tasks such as DoorKey, Maintenance, FrozenLake, and five synthetic families with known feature structure) plus real mouse maze data. No neural network appears anywhere in the paper.

## How they did it

They fix one reference action per state (in practice the most-often demonstrated one) and read the advantage of every other action over it as a temperature-scaled log ratio of the expert's action probabilities; stacking these rows gives a linear operator from value functions to observed advantages. Every value function that reproduces the observed advantages is compatible, so the authors search the **whole compatible set** rather than one solver's answer. Attributions are then projections of a value function onto an additive model, which makes each attribution a weighted sum of state values; the weights are the definition of the credit. Identification is a rank test: an attribution is determined by the data if and only if its weight vector lies in the span of the visited constraint rows, and any non-identified attribution can be pushed arbitrarily positive or negative by adding a compatible perturbation. For certification, each action pair gets an anytime-valid confidence sequence over its probability from beta-mixture likelihood ratios with a union bound over states and actions, which widen into bounds on each advantage. The attribution's interval is the minimum and maximum of its weighted sum over the box of feasible advantages — two linear programs — and a sign is certified when that interval excludes zero. An empty feasible box rejects the premise that the demonstrations came from a Boltzmann-rational expert under the stated dynamics. They compare against a likelihood baseline (same smoothing, same additive model, no abstention), a per-advantage bounding baseline that drops the coupling, and maximum-entropy inverse reinforcement learning explained with the same additive model.

## What counts as an explanation here

Not a description and not a causal claim: a **set of signs, each with an interval, over the compatible rewards**, at stated confidence, with abstention on everything else. The paper is explicit that a certified sign is a property of the chosen attribution — relative to those features, that catalogue, that reference distribution and that additive model — and not a causal effect of the feature on behaviour. It is partial by construction and it does predict something, but only sign-level and only over the feasible set. Attribution is framed as a Shapley value of an interventional game under the product of the reference marginals.

## How they judged success

Coverage of the true attribution interval, sign accuracy of certified attributions, the share of attributions certified (counted over non-trivial attributions only), and relative error of the value attributions against the true ones under the same additive model. Controls: a maximum-entropy baseline that assumes a different expert, the likelihood baseline without abstention, and the per-advantage baseline for the value of coupling. Small and large sample regimes. A placebo port in the maze as the real-data control.

## What they found

Over 240 environments and 225,600 attribution signs, CIFA certified 41,272 signs and none of them was wrong; every attribution interval contained the true attribution. The likelihood baseline without abstention assigns the wrong sign to up to 13% of attributions at the small sample, and maximum entropy up to 43%. Coupling advantages through the shared value function narrows their intervals by up to 46% relative to the per-advantage baseline. More demonstrations lower the relative error of both estimates in every family and raise the certified share, but slowly in the two families whose experts rarely take some actions. The additive model itself fits well when handed the true values, and misses on the two families with feature interactions or unmodelled state information. With a small uniform perturbation to the dynamics, coverage stays near-complete and no certified sign is wrong. In the mouse labyrinth — a binary tree of 63 junctions and 64 dead ends — water-restricted animals reach the port in 80% of bouts and certify a positive port-direction advantage at 19 of those junctions before their first arrival, with none certified negative; water distance is the only feature with certified contrasts, 12 of its 36 identified ones, all pointing toward the water; after the first arrival no water-distance contrast is certified and the junctions along the port corridor certify the way back. Unrestricted animals reach the port in only 20% of bouts and mostly certify turn biases (25 junctions) rather than water distance (3 contrasts). A placebo port at any other dead end certifies none of the water contrasts, which rules out "any dead end causes a turn-back".

## Limits and open problems they name

The guarantees hold only under known dynamics and a stationary Boltzmann-rational expert with a state-only reward; the authors list learned dynamics, non-stationary experts and deep inverse Q-learning as extensions. The temperature is unknown but only rescales the bounds. Identification is a rank condition on the visited rows, so everything unvisited is free. Symbolic features and a fixed catalogue are assumed throughout. The real-data reading needs the assumption of one stationary policy per cohort and per phase, pooled over animals, and only same-depth-parity contrasts are identified.

## What we take from it

Three transferable pieces. **(1) Explain the feasible set, not the fit.** Anything we report from an under-determined inversion — a probe direction from a rank-deficient regression, an attribution from a set of equally-good explanations — should be reported as a statement about the entire set of solutions consistent with the data, so the number we hand over does not move when someone else's solver picks a different point in that set. **(2) A rank test before any credit.** Identification here is literally "is this weight vector a combination of the rows the data actually visited", which is the cheapest possible precondition and is checkable before an intervention ever runs. **(3) An empty feasible set is a result.** If no explanation in the family can fit, the right output is to reject the premise (wrong expert model, wrong dynamics, wrong feature set), not to return the best-fitting wrong one. Also worth copying: attributions are reported relative to a named reference distribution and a named additive model, and the paper says so in the same sentence as the claim.

## Tags

unit: whole-model | feature | direction
form: causal-abstraction | description | probe
method: weight-analysis | attribution | other
eval: faithfulness | benchmark | prediction/simulation
goal: understanding | evaluation-of-methods | science

---

**Note on scale.** This is a tabular paper with a six-page limit; the certified shares in the main table are mostly modest (a handful of percent to about forty, with two families higher on the large sample, and one family certifying nothing on the small sample), and the authors count certification over non-trivial attributions rather than over all of them, which they state in the table caption. The guarantees are exact only under stated assumptions and are certified at a stated confidence, so "never wrong" is a statement about this family of environments and this confidence level, not a theorem about arbitrary attributions. Nothing here is about a language model: the object is a reward function over a small tabular state space, and the authors' own extension list (learned dynamics, deep inverse Q-learning) marks how far the setting is from a transformer.
