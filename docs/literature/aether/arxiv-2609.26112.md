# Certified Mechanistic Interpretability: Lifting Single-Input Findings to Bounded Neighbourhoods

- **Key:** arxiv-2609.26112
- **Authors / organisation:** Zhen Zhang, Yanliang Huang, Peng Xie, Wenyuan Wu, Amr Alanwar; School of Computation, Information and Technology, Technical University of Munich, Germany
- **Date:** 2026-08-17 (v1, the only build)
- **Link:** https://arxiv.org/abs/2609.26112
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Mechanistic interpretability finds circuits by looking at one input at a time, and an observation on one input is not a statement about the model. The authors want to know whether a head's role — what it attends to, how concentrated it is, how much mass it puts on the evidence tokens — still holds when the input moves inside a small but non-trivial region. Their opening example is a two-head induction model at perfect accuracy where ablation rates the heads equal and the gradient norm makes one head about 5×10⁴ times more sensitive; pruning by gradient therefore keeps the head that turns out inert and discards the one that actually tracks the duplicated token. The larger goal is to give interpretability the thing verification already gives outputs: a certificate over a whole neighbourhood, not a point estimate. They are explicit that this is a step toward a white-box model you can make decisions with.

## What they studied

A 2-layer post-LN transformer encoder (d = 8, 2 heads, S = 4, 1,218 parameters) trained to perfect accuracy on a synthetic binary task, a 4-layer synthetic for depth scaling, BERT-tiny on SST-2, and GPT-2 small (124M) plus one GPT-2 medium cell (355M). The unit of analysis is **one attention head's softmax weight vector at one query position**, and beyond that a **cross-head conjunction** of per-head certificates. Notably they do not study output logits except for end-to-end sanity checks; the certified object is internal throughout.

## How they did it

The perturbation set around a clean input is encoded as a constrained polynomial zonotope (CPZ) — a set representation that carries polynomial constraints alongside its generators — and propagated through the transformer block. Because CPZ multiplication is exact, the bilinear query-key product survives as a degree-2 polynomial in the perturbation factors, where CROWN-style linear relaxation throws that structure away. Softmax and the feedforward activations are relaxed, but the **simplex constraint** (weights sum to one, all non-negative) is injected as a linear CPZ constraint and preserved through every later operation, and the LayerNorm algebraic identity (the squared normalised coordinates sum to the dimension) is preserved exactly. Three queries are then posed over the feasible attention polytope: top-k stability (is the set of k highest-attended tokens invariant?), evidence mass (does a chosen token set keep at least a share τ of the mass?), and attention entropy (what range of concentration is reachable?). Each is a small linear or concave program over the simplex and is solved greedily or by bisection in O(S) or O(S log S). For depth, instead of propagating generators layer by layer (which explodes), they linearise the block stack **once at the input**, build a Jacobian zonotope keeping the top-K_J columns by ℓ1 norm with one dependent remainder per token, and reduce order the standard way. They compare against plain polynomial zonotopes, CROWN, IBP, an α-CROWN variant, and Monte Carlo plus projected gradient descent, which serves as an empirical upper bound on the certifiable rate rather than ground truth.

## What counts as an explanation here

A **certificate**: a proof, in a fixed sound-propagation calculus, that a stated property of one head's attention pattern holds for every input in a bounded region. It is partial by construction — it certifies top-k membership, evidence mass or an entropy interval, not what the head computes or why. It predicts in the strong sense the project cares about: given the region, it says what the attention will and will not do, and where the certificate fails it says only that this method could not prove it, not that the property is false. The three queries are deliberately complementary so that a head can fail on one axis and pass on another.

## How they judged success

Certificate rate — the fraction of queries certified at a given perturbation radius — against MC+PGD as the empirical ceiling, with 95% Clopper–Pearson binomial intervals in an appendix. Methods compared: CPZ vs PZ vs CROWN vs IBP vs Monte Carlo. Soundness checked by searching for counterexamples against MC+PGD across 450 (sample, radius) pairs on BERT-tiny and GPT-2. Tightness measured as the CPZ–MC percentage-point gap and as bound width against box and IBP bounds. The pruning case study is judged on adversarial accuracy at three radii, over 20 seeds, with a one-sided Wilcoxon signed-rank test, and on attention-position flip rates under targeted PGD as an external check that the certified "responsive" head really is the input-tracking one.

## What they found

CPZ matches MC+PGD exactly on the synthetic Layer-0 cell (85.0% both) and stays close on BERT-tiny Layer 1 (92.5 against 95.0), where IBP gets 3.8% and CROWN 51.2%. On GPT-2 Layer 0 it reaches 70.2 against 72.7; the gap widens with depth and width (47.9 against 78.1 at GPT-2 Layer 1; 41.1 against 90.9 on GPT-2 medium at a cost of roughly 2,700 s per sample), and they attribute the gap to truncating the Jacobian to 128 of 6,144 columns rather than to unsoundness. End-to-end they report 95.0% on BERT-tiny SST-2 and 90.0% on GPT-2 top-20 next-token. The cross-paper replication is the sharpest result: on 60 IOI-pattern sentences the two published duplicate-token heads, which clean attention scores 60/60 and 36/60, split into 100% and 1.7% certified stability at radius 5×10⁻⁴ — a 98-point robustness gap invisible to single-input inspection — and as a *pair* they certify joint robustness on only 1 of 60 prompts, whereas a pair the authors found empirically stable certifies 60/60. On 30 induction prompts, 10 of 12 heads pass all three queries and the two remaining heads fail on orthogonal axes, each passing single-input checks. In the pruning study, CPZ-guided pruning reaches 100% adversarial accuracy at all three radii versus 100/90/90 for gradient-guided, and 84.5% against 78.5% averaged over 20 seeds (p = 0.0042), with targeted PGD confirming the head CPZ called responsive flips attention 3.7× more often.

## Limits and open problems they name

The tightness gap grows with model width and is dominated by Jacobian truncation, not the theory. The 40% full-vocabulary end-to-end figure is dominated by a conservative Lipschitz tail, not the core machinery. Multi-layer recursion is demonstrated to four layers on a synthetic only. The pruning study is a minimal proof-of-concept on 1,218 parameters and the authors state plainly that transfer to fine-tuned LLM heads is open. Discrete-token and counterfactual analyses are out of scope, so the whole framework certifies continuous embedding-space regions and never the token swaps a practitioner would actually make. Cross-seed variance for the trained transformer is unmeasured. Circuit-level certification across *composing* heads is named as the natural next step and is not attempted — the cross-head construction is a conjunction of independent per-head certificates, not a treatment of interaction.

## What we take from it

A **method** and, more importantly, a **reporting discipline**: a mechanism claim is worth more when it comes with the neighbourhood, the query, and the failure boundary attached. Concretely: (1) any claim that a unit "does X" should name the region over which that was checked and the propagation method, because a point observation and a neighbourhood certificate can rank the same two heads in opposite orders; (2) three orthogonal queries on one head beat one scalar — the 10-of-12 and the two orthogonal-failure heads are the cheapest demonstration in the folder that a single sensitivity number cannot identify a role; (3) the **simplex constraint is the whole trick** — a certification that ignores the fact that attention weights must sum to one is not merely looser, it is qualitatively weaker, and their separation theorem makes that exact; (4) the **gradient-norm versus certified-attention dissociation is a warning for our probing**: local loss sensitivity and worst-case behavioural change are different quantities and routinely point at different units, so a probe-selected unit is not automatically the unit whose behaviour changes under intervention. A **warning** too: their certificates are sound but the reported rate is bounded by truncation, so a low certificate rate must never be read as the absence of the property — the same asymmetry run 1159 formalised for patching designs, here answered on the positive side. And the limits name the gap we would have to close: everything certified here is continuous, single-head, and attention-level.

## Tags

unit: head; form: description
method: other; eval: faithfulness
goal: understanding; evaluation-of-methods
