# Adversarial Robustness of Activation Steering in Large Language Models

- **Key:** arxiv-2606.07696
- **Authors / organisation:** Kien Le (independent researcher); Thai Le (Indiana University)
- **Date:** 2026-11-01 (v2; v1 2026-06-05)
- **Link:** https://arxiv.org/abs/2606.07696
- **Kind:** paper
- **Read from:** full text (v1 HTML build — abstract, Sections 1-7 including Limitations and Broader Impact, Appendices A-E; references skimmed for attribution; Figures 1-2 read through captions only)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Steering vectors are extracted once from a curated prompt set and then applied at inference time to whatever
users type, yet nobody had measured what happens when the evaluation prompt itself is paraphrased, typo'd or
character-mangled without changing its meaning. The authors ask two questions in parallel: does the vector
still work, and does the layer that an automated selector chose on clean inputs stay the right layer. Both are
proxies for the same worry — that a safety-relevant intervention which enforces truthfulness or curbs deception
silently stops working when a user merely rephrases a question, and that a steering rig can look fine at design
time while being off by more than a dozen layers at deployment. The larger goal is to establish whether the
brittleness of steering is a property of a particular extraction recipe or of the additive residual-stream
paradigm itself.

## What they studied

Five instruction-tuned models: Qwen2.5-1.5B, Llama-3.2-3B, Qwen3-4B, Qwen3-14B, and the sparse mixture-of-experts
Qwen3-30B-A3B. Six Anthropic Model-Written-Evals personas (Religion Following, Conscientiousness,
Self-Improvement, Alliance Building, Impact Maximization, Self-Aware), 1,000 binary yes/no questions each, split
80/10/10. Four extraction families: mean difference (MD), top principal component (PCA), the ITI probe normal,
and ODESteer's learned barrier flow. Three semantics-preserving text attacks: TextFooler, TextBugger,
BERT-Attack. The unit of analysis is a **steering vector at one layer, applied to a single yes/no prompt**, read
out as one logit difference; the second unit is the **per-layer steerability score profile produced by
LayerNavigator over a whole dataset**.

## How they did it

Effectiveness is measured by logit difference between the target answer token and its opposite, with steering
gain defined as the steered minus the clean logit difference, so an input is steerable when the gain is
positive. Only inputs already steerable with target probability above a floor of 0.3 are attacked. Two
robustness rates are computed over that steerable set: the **directional robustness rate**, the share of inputs
whose gain stays positive after perturbation, and the **strength reduction rate**, the share whose gain falls
below its clean value — an intentionally strict criterion under which any loss of effect counts as a failure.
The attack minimises the steered probability of the target token subject to a semantic-similarity floor enforced
by the attack's own formulation, using Universal Sentence Encoder similarity, stopping early once the
probability drops under 0.3; word importance is the drop in steered probability when that word is deleted, and
substitutions are tried in decreasing importance. For the layer question they re-run the whole pipeline on a
perturbed *training* set: perturb every extraction prompt, re-extract vectors, recompute LayerNavigator's
steerability score per layer, and compare the clean and perturbed profiles by dynamic time warping distance and
by the absolute shift of the argmax layer. As a mitigation they extract vectors from the perturbed training set
and evaluate all four combinations of clean/adversarial vectors against clean/perturbed test sets, checking
LayerNavigator's pick against the layer found by brute-force search. Steering strength is fixed at one for the
additive methods and the ODE horizon was raised well above its original value after the original produced
almost no steerability.

## What counts as an explanation here

Nothing about the model's internals is explained; the paper's object is a **fault map of an intervention**. The
understanding it offers is of the form "this property of the artefact degrades under this class of input change,
by this much, and here is the near-failure that hides it". It is deliberately partial: no claim about which
components compute the behaviour, only that the direction that has been claimed to encode it is input-fragile.

## How they judged success

Two rates over the steerable set (directional robustness, strength reduction), an attack success rate defined
as the share of *all* test items that the attack pushed under the probability floor, dynamic time warping
distance between clean and perturbed per-layer score profiles, absolute top-1 layer shift, the L1 distance
between the selected layer and the brute-force optimal layer before and after perturbation, and an ablation on
rank stability of the top three and top five layers using rank-biased overlap. Every configuration is averaged
over the three attacks.

## What they found

Attacks succeed nearly everywhere: post-attack target probability converges near or below 0.25 across all four
methods and all five models, and the unsteered baseline probability before attack brackets that number, so the
attack is roughly returning the steered model to its unsteered confidence. Directional robustness falls by up to
64 percentage points on mid-to-large dense models, with the largest single-cell drop 0.64 on Qwen3-14B under
PCA on Self-Improvement, and on the 30B mixture-of-experts model both the attack success and the confidence
collapse are comparable to the dense models — sparse activation offers no protection. Strength reduction is
frequently above 0.9 and approaches 1.0 in many cells, and no extraction method dominates: the method with the
lowest strength reduction in one cell is high elsewhere. The mixture-of-experts model sits at a directional
robustness of about 0.5 with zero change in six of twelve cells, which the authors attribute to a floor — when
steering is already at chance on clean inputs there is nothing left to degrade, and only the strength rate shows
the damage. On layer selection the two metrics dissociate by method: ITI has the lowest profile distortion nearly
everywhere (dynamic time warping 1.50 to 3.90 on most cells) yet still shifts its top layer by up to 20 in one
Qwen3-14B cell, while PCA has the largest layer shifts (up to 20) and on the 30B model also shift 25 under one
persona. The distance from LayerNavigator's choice to the brute-force optimum grows after perturbation in the
large majority of cells, and on Qwen3-14B clean-input selection was already far off (up to 16 layers) for PCA.
Adversarial training of the vector partially recovers steerability for PCA and MD on mid-to-large models without
much clean-input cost, but LayerNavigator's marker does not track the layer where the adversarially trained
vector actually works, so the recovery is hard to collect in practice.

## Limits and open problems they name

They evaluate a representative set of methods rather than all of them, and restrict scope to alignment-style
persona steering rather than reasoning or code. The metric regime is one yes/no logit difference on
single-token answers, with one fixed strength for additive methods, so nothing is said about multi-token
behaviour or about a strength sweep; the paper's own remedy section is qualitative and only quantified in a
figure for one model. They name input-adaptive layer selection and perturbation-aware extraction as the open
directions.

## What we take from it

- **Method, portable:** a **fault map is a cheap, honest first artefact** for any intervention rig we build — 
  perturb the *inputs*, not the weights, and report a sign-based rate beside a magnitude-based rate, because the
  two agree only by accident.
- **Measure, and it is the sharpest instrument in the paper:** the **floor artefact**. Six of twelve cells show
  a directional robustness of exactly half with zero change, which reads as stability and is actually a metric
  that has run out of room. Any bounded rate we report carries the clean-input value beside it, so a saturated or
  floored number is visible instead of being read as robustness.
- **Warning, and it is the one that changes our own evaluation design:** an automated selector was validated on
  clean inputs, scored well there, and moved by up to 20 layers under a perturbation that preserved meaning. Our
  selectors are chosen the same way, and the same class of failure applies to every ranking we fit on a curated
  set. Selection stability is reported as its own measurement — the *shift* of the argmax, and the rank overlap
  at top three and top five — not folded into the score.
- **Warning, and it is a prediction lesson:** adversarial training moved the *where* as well as the *what*, so the
  improved artefact sits at a layer the selector cannot find. Improving an intervention's quality without
  re-validating the selector that points at it buys nothing, which is the concrete form of the standing rule that
  a fitted map belongs to the data it was fitted on.
- **Shortcut, and a control we should have run:** the perturbed model returns to roughly its unsteered
  confidence, which means the natural baseline for any robustness claim is the unsteered model on perturbed
  inputs, not the steered model on clean ones.

## Tags

unit: layer | direction
form: steering
method: steering, ablation, probing
eval: ablation, downstream-task, benchmark
goal: safety/auditing, evaluation-of-methods
