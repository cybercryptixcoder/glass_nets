# Reluplex made more practical: Leaky ReLU

- **Key:** arxiv-2612.04451
- **Authors / organisation:** Jin Xu, Zishan Li, Miaomiao Zhang, Jing Liu (Tongji University; East China Normal University) and Bowen Du (University of Warwick)
- **Date:** 2020 (IEEE ISCC 2020); arXiv posting 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04451
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 1 (background)

## What they wanted, and why
Reluplex gave the field a complete SAT-based procedure for exactly characterising a ReLU network over a bounded input box, and that procedure sits underneath much of what the interpretability survey means by "an exhaustive account of one region". Its activation rule was hard-wired to ReLU, though, and ReLU units die under large learning rates. The authors wanted the same exactness for Leaky ReLU, so that a network built to avoid dead units could still be verified rather than merely attacked. The larger goal is the one every verification paper shares: turn "we measured that the model is wrong here" into "here is the region where it cannot be wrong, with a certificate".

## What they studied
Small, ordinary feed-forward networks with one and two hidden layers, built for a tabular medical classification task. The unit of analysis is not a neuron or a feature but the **pair** — the preactivation variable feeding a nonlinearity and the variable it writes out — together with the variable bounds the solver maintains around it. Because Leaky ReLU is still piecewise linear, the only thing that changes with the activation is the relation between the two members of the pair, so the paper's real object is the bookkeeping that relation induces on bounds.

## How they did it
The solver is the simplex method over a tableau of linear constraints, with nonlinearities handled lazily: an assignment is proposed, broken pairs are repaired by derivations that shift one member toward the other, and any pair whose bounds prove its regime outright is fixed and dropped from the search. Four derivation rules are altered or added. The two repairs that push an assignment from the input side split on the sign of the output variable — above zero the pair behaves exactly as in ReLU, below zero the relation is the leaky one and the repair divides by the leak, which the ReLU version never had to do because its inactive output was pinned at zero. The output-side repair and the success rule simply substitute the leaky expression for the ReLU one. Elimination changes too: in the inactive regime a Leaky ReLU pair can have **both** members negative, whereas in ReLU only the input side could be, so the paper adds a case split on which member carries the negative bound, re-expressing the tableau and the assignments around the linear relation the pinned regime implies. Soundness and completeness are argued by replaying the original proof's structure — its three lemmas about how the tableau, the bounds and the constraint set are preserved across derivations — against the modified rule set. Empirically: a fully connected 18-36-36-3 network on the Cardiotocography dataset, 18 attributes as inputs and three fetal-health classes, with the leak fixed at one-tenth; three correctly classified examples per class are then checked over a growing perturbation box, six rounds, until the solver either certifies the box or returns a counterexample.

## What counts as an explanation here
A certificate, not a description: over a box centred on one input, either "every point in this box shares this output label" or a concrete point that does not. It is complete and exact with respect to the network's arithmetic and the stated box, and it predicts that no input in the certified region will change behaviour. What it never provides is an account of *why* — which unit carried the decision, which direction mattered, what the model is computing — and it says nothing at all outside the box it was given.

## How they judged success
Soundness and completeness of the modified calculus, argued rather than benchmarked; then, per held-out example, the largest perturbation box at which the solver still returns a certificate, with the box at which it returns a counterexample treated as evidence the certificate is not merely conservative. There is no comparison against another solver on runtime or solved instances, no ablation of the new rules, and no baseline armed with an attack that could be checked against the solver's answer.

## What they found
The solver returns a certificate or a counterexample on every one of the nine examples at every box size tried, and the largest certified box differs substantially between examples assigned the same label — with the boundary at a perturbation of 0.025 for one normal-class example against 0.03 for its two class-mates, and 0.015 for one suspect-class example against 0.03 for the other two. Several examples already fail at the smallest box tried, which is the paper's practical point: robustness here is per-example and small, and only an exhaustive method can say so.

## Limits and open problems they name
Only Leaky ReLU was added — no other activation, and no recurrent architecture, since the solver has no way to treat a cyclic dependency. Every experiment is one tiny network on a 23-attribute tabular dataset with nine verification runs per box size, on a laptop-class CPU; there is no scaling study, no runtime table, no comparison with a general-purpose SMT solver as the baseline, and no check that the solver's counterexamples are found as readily as an attack would find them. The underlying Reluplex was known to scale poorly past small networks, which the paper does not revisit.

## What we take from it
A **form**, and its price. The paper is the folder's cleanest instance of an exact finite region: the answer is a maximal box and the audit is a counterexample just outside it, which is the strongest possible answer to "is this input's behaviour locally fixed" and the only kind of claim a white-box account can make that is falsifiable by a single point. It also supplies the **enumeration discipline** the folder keeps proving it needs — the inactive regime of a piecewise-linear unit is not one case but one case per member of the pair, and every one of them must be spent before the answer is exact. Against that, the price is visible in the same short text: exactness costs an exponential search that this paper demonstrates only on a two-hidden-layer network, and the output is a yes/no plus a witness, carrying nothing that a reader could carry from one input to the next. Read against the scaling entries, it is the opposite pole: there the cost was a solved approximation of the *average* case, here the cost of certainty is that only the *individual* case is affordable. Useful to us as the definition of what "prediction under intervention" would mean if we could afford it, and as a reminder that a certified box is a bound on member networks' behaviour, not a model of why.

## Tags
unit: circuit
form: program
method: other
eval: prediction/simulation
goal: safety/auditing
