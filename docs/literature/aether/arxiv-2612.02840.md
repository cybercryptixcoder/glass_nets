# Learning interpretable Schur forms of recurrent weight matrices

- **Key:** arxiv-2612.02840
- **Authors / organisation:** Alexander Lanine (Program in Applied and Computational Mathematics, Princeton University); Liana Akobian and N Alex Cayco Gajic (Group for Neural Theory, Département d'Études Cognitives, École Normale Supérieure, PSL)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02840
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Every square matrix has a real Schur decomposition: an orthogonal change of basis that turns the matrix into a block-triangular form whose off-diagonal entries are read as one-way connections between modes, i.e. the matrix is rewritten as a cascade of oscillators and relaxors that push into each other but never back. For a recurrent network this turns an opaque weight matrix into a diagram of forward influences, which neuroscience has used for years to describe working memory and transient amplification. The circular problem is that the decomposition is not unique: the eigenvalues may be placed down the diagonal in any order, and each ordering redistributes the same total off-diagonal mass into a completely different-looking cascade. The authors want to invert the situation — instead of accepting whatever cascade the linear-algebra library returns, search over the equivalent decompositions for the one that best matches a structure the analyst is hypothesising, and measure how reliably that search finds it. The larger goal is what we care about: reading a network's function off its weights.

## What they studied

The object is a dense real matrix A, either synthetic with a planted Schur form or a real trained/biological connectivity matrix. Synthetic: n from 10 to 125, motifs of three families (chain, β-banded, block-modular), noise levels 1/√SNR from 0 to 0.45, 50 matrices per condition, up to 25–100% complex eigenvalue pairs. Real: single-layer tanh RNNs with n ∈ {10, 25, 50, 75, 100}, ten networks per size, trained on a pulse-relay task with the readout frozen at a random orthogonal Q (about 300 hours of compute); and the 46×46 EPG submatrix of the FlyEM Hemibrain *Drosophila* connectome. The unit of analysis is the whole weight matrix and its modes — no neurons, features or probes.

## How they did it

1. Write the target motif as a binary mask M marking the entries that *should not* be present in the triangular form; the loss ‖M ⊙ T‖² is zero exactly when the form lies inside the motif.
2. Notice that searching the admissible forms directly is a factorial search over eigenvalue orderings — plus a nested continuous search over rotations inside each complex pair — and is conjectured NP-hard (Appendix F reduces Minimum Bisection to it at leading order).
3. Relax it: optimise Q over the special orthogonal group SO(n) with a combined loss, one term penalising anything above the diagonal (so the result stays a valid Schur form) and one penalising mask-marked entries below it, λ = 0.5 throughout.
4. Solve with Riemannian conjugate gradient (PyManopt, autograd gradients) from many random Haar-distributed restarts, keeping the run with the lowest loss.
5. Score with a *motif score*: the share of the recovered form's Frobenius mass that falls inside the planted support, in [0, 1]; because the Frobenius norm is invariant under orthogonal similarity the denominator is the same for every candidate.
6. Compare against two baselines: the library's default Schur decomposition, and their own greedy combinatorial reordering that swaps eigenvalue blocks to reduce the same loss.
7. Add two search wrappers for cases where the motif is not given: bisection on the bandwidth for banded structure, and a recursive splitter that accepts a split only when its size-normalised off-block loss falls under a tolerance τ.
8. For the RNNs, freeze the readout at a random orthogonal matrix so the sequential solution must live in a rotated basis — the recurrent weights then look unstructured — train, and run the chain search on the learned matrix.
9. For the connectome, scramble the neuron order with a known permutation and test whether the search can order it back, using a symmetric band mask plus a non-negativity penalty and an ℓ1 penalty pushing Q towards a permutation matrix.

## What counts as an explanation here

A structured matrix in an orthogonal basis: the recovered Schur form plus the rotation that produced it, read as a functionally feedforward circuit — which mode feeds which, over how many steps, and which groups of modes never interact. It is partial by construction and explicitly hypothesis-conditioned: the analyst names the motif, and the method reports how well the matrix can be bent into that shape and where. It is not a description of what the weights compute, and the authors say so; it is a claim about connectivity architecture that constrains, but does not determine, the dynamics.

## How they judged success

Motif score against the planted support, recovered bandwidth β̂ against the true one, block-size accuracy (1 only if the number and size of every module is exactly right), and agreement with the no-K-given ceiling through area under the curve. Baselines are the naive decomposition and the greedy reordering. Controls: for each motif a negative control on random Gaussian matrices with no planted structure, to confirm the score separates the two; and for the optimisation budget, curves of best-of-k scores across restart counts. Motif score is also checked under an ℓ1 penalty swept over {0, 0.1, 0.5, 1} and under an eigenvalue-complexity sweep, and a hypothesis-free sparsity objective is tested with a control initialised at the planted matrix.

## What they found

For noise-free real chains the search reaches motif score ≥ 0.95 at every n tested; greedy matches it up to n = 25 and then degrades. At 1/√SNR = 0.32 with n = 125 the search holds a mean score above 0.9 on real chains where greedy scores 0.62 and the naive decomposition 0.58. With mixed complex pairs it stays above the naive decomposition at every n and complexity, median at least 0.80 up to n = 125. Banded structure at n = 125 and 1/√SNR = 0.1 gives a median score of at least 0.96 against 0.69–0.79 for greedy, and the estimated bandwidth never exceeds the true one. Modularity recovers with median score above 0.98 at every n when the block count is given, and the recursive splitter reaches block-size accuracy of at least 0.88 up to 1/√SNR = 0.2 and 82–91% of the known-K area under the curve at τ between 0.04 and 0.06. On the negative control the score is higher for matrices carrying the motif than for random ones at every n, and a larger λ widens the gap. On the trained RNNs the chain search recovers chain structure across n where greedy performs no better than the naive decomposition. On the scrambled fly connectome the recovered almost-permutation restores the banded ring ordering. The hypothesis-free ℓ1 objective does not work: at d = 0.05 and n ≥ 50 the best of twenty restarts is markedly denser than the planted matrix (ℓ1 ratio 1.4, ℓ0 ratio 5.5), and for d ≥ 0.2 the planted matrix is not even a local minimum of the objective.

## Limits and open problems they name

The relaxation stays non-convex and the answer is only identified up to equivalence classes — sign flips and rotations of complex-pair subspaces survive. The method needs a target motif in advance and is not a discovery procedure. The Schur decomposition captures only part of the dynamics and says nothing about transient amplification, for which they point to pseudospectral analysis. They assume the weight matrix is given and note that extending this to firing-rate recordings would be hard. The optimisation settings were not tuned: restarts past the first few add at most 0.005 in score at n = 125, initialising from the naive Schur basis already lifts the chain score at n = 50 from 0.962 to 0.976, and relaxing the stopping tolerances buys a large speed-up while barely moving the score. The NP-hardness claim is a conjecture backed by a leading-order reduction, not a proof. Modular search partitions eigenvalues without ordering them inside a module.

## What we take from it

A method, a measure, and — most importantly — a warning. The method: when a canonical decomposition of weights is non-unique, treat the family of equivalent decompositions as a search space with a hypothesis-shaped loss and choose the member that the hypothesis explains best, reporting the score. The measure: motif score as a share-of-mass-in-the-declared-support, computed against a permuted/scrambled control and reported as a curve over problem size and noise rather than a single number. The warning is the strong one. Two forms of the same matrix are orthogonally similar and imply visibly different circuits, and the off-diagonal mass is provably invariant across the family, so an unqualified claim of the form "these weights implement a chain" is a statement about which admissible basis the software happened to pick. Any weight-level description we publish must therefore name the basis it is in, say what invariances remain, and — where the description is used to predict behaviour — show that the prediction survives an arbitrary orthogonal reparameterisation of the same weights. This is run 1317's basis-change rule arriving for real, with a constructive answer attached: do not fix the convention, search it, and report the score of the best-fitting member plus the size of the equivalence class. The hypothesis-free result is the second, quieter lesson: unconstrained sparse discovery is unbounded from below — a denser matrix can beat the planted one on the very loss that is supposed to find it — so every search over representations needs a declared target, or a control planted at the truth, before its output means anything.

## Tags
unit: weights
form: decomposition
method: weight-analysis
eval: prediction/simulation
goal: understanding
