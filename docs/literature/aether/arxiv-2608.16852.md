# What Do Compliance Detectors Read? An Audit of Activation Probes and Guard Models

- **Key:** arxiv-2608.16852
- **Authors / organisation:** Saisab Sadhu, Aadit Sengupta, Vinay Kumar Sankarapu, Pratinav Seth; Lexsi Labs
- **Date:** 2026-08 (v1 2026-08-17)
- **Link:** https://arxiv.org/abs/2608.16852
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

A regulator-facing deployment checks model outputs against written rules, and that check is now usually a guard model or an activation probe. The authors ask what such a detector is actually computing when it returns a verdict. A detector can either compose the supplied rule with the case in front of it, or recognise that the case merely *sounds* like a violation and ignore the rule. Ordinary accuracy cannot tell these apart, because the two agree on any benchmark whose label happens to correlate with how the text sounds. The paper therefore builds the counterfactual test that separates them, applies it to a whole class of detectors, and reports that the class fails it. The larger goal is a statement of what an activation readout may and may not be credited with, which is the same question our white-box model has to answer about its own components.

## What they studied

Twelve decoder transformer models across four families and 1B to 72B parameters, with Llama-3.2-1B-Instruct the primary arm. The unit of analysis is a **direction in the residual stream at the final token** (a difference of class means), plus the deployed guards treated as black boxes: Llama Guard 3, Qwen3Guard, WildGuard, HarmBench's classifier, SIREN, GLiGuard and Latent Policy Guard, beside an 8B zero-shot judge, a gradient-based training-free detector (GradSafe) and lexical baselines. Data: an outcome-ablated compliance corpus of twenty regulatory domains (labels written into the text removed first), six further public compliance benchmarks, seven safety benchmarks, and two purpose-built counterfactual sets.

## How they did it

They build the score as a normalised difference between the mean activation of adherent and violating calibration texts at one layer, then classify by projecting a new text's last-token activation onto that direction and thresholding — nearest-centroid, i.e. Fisher's linear discriminant under identity covariance, with no gradient step. The layer and the threshold are each picked on a separate held-out slice, so the whole pipeline consumes labelled pairs on four disjoint slices (train, layer-validation, threshold-validation, test). Before reporting any result they audit the benchmark itself: the corpus states the regulatory outcome in the input, and a policy-blind bag-of-words model reproduces it, so the authors strip that field, show the ablation barely changes detection (because the label is encoded redundantly in the scenario), and then report every number on ablated inputs. The core test refits the score from scratch on texts where the rule block has been deleted, shuffled, or replaced by another domain's rule — a wrong-domain rule carries no information about the label, so a detector that uses the rule must get worse. They add a fixed-scenario set where a byte-identical scenario is paired with a permissive and a prohibitive rule, and then a crossed design of two hundred templates in eight domains: each template supplies two rules and two scenarios in a two-by-two grid, with labels computed by a numeric threshold comparison, arranged so neither the rule text nor the scenario text alone predicts the label (verified by a lexical classifier scoring exactly chance). Finally they test whether the direction transfers, calibrate-once to held-out distributions, and whether using it to rank sampled candidates beats picking at random.

## What counts as an explanation here

A **steering-style direction plus a threshold**: a single vector, calibrated from a small set of labelled pairs, that is read as "broad compliance-risk direction" rather than as a rule-specific adjudication direction. It is explicitly partial and explicitly bounded — the authors state what the direction cannot be credited with (composing rule and scenario) and argue the score is best interpreted as a generic violation register. No claim is made about what the direction means mechanistically; the contribution is the counterfactual protocol that lets a reader establish such limits for any detector, theirs included.

## How they judged success

Primary metric AUROC, with false-positive rate at fixed 95% true-positive rate as the operating point and AUPRC as a re-expression, all on outcome-ablated inputs. Two matched baselines run beside every arm: a **budget-matched random direction null** (two hundred random unit directions pushed through the same hyperparameter search) and a **lexical floor** (the maximum over TF-IDF, keyword, length, VADER, a same-model yes/no verdict logit, an SST-2 sentiment direction, and an unsupervised refusal direction). Statistics: paired bootstrap with 2000 resamples and Benjamini-Hochberg correction across the twenty domains, Clopper-Pearson bounds where a cell saturates, and a reference-implementation check to 1e-9. There is a **pre-registered gate** committed before any experiment: beat the maximum trivial floor with a corrected interval excluding zero in at least twelve of twenty domains. Selection is scored as best-of-k against a random-selection arm by captured headroom, i.e. the fraction of the gap between random and an oracle pick that the scorer recovers. Robustness is probed by GCG suffixes, one non-adaptive and one optimised white-box against the direction itself.

## What they found

- The gate **fails**: eleven of twenty domains clear the floor, against a pre-registered bar of twelve. Mean score 0.952 against a mean per-domain maximum floor of 0.925; the strongest single floor is a sentiment direction fitted on movie reviews, which is the maximum in fourteen domains. The authors report the shortfall deliberately, and note one earlier pass rested on a floating-point boundary that fails under exact arithmetic.
- **The rule is optional.** Deleting it moves mean AUROC by +0.003, with no significant drop in any of twenty domains; shuffling it or substituting another domain's rule does the same. Rule-only inputs collapse detection to 0.563, so the test has power. The result replicates across five models and holds under a surface-matched flip set where the scenario is byte-identical and only the policy changes.
- On the crossed benchmark, where the label cannot be read from either text alone, every cheap detector sits at or near chance — frozen probes 0.50 to 0.54, the deployed guards 0.50 to 0.52, the policy-conditioned guard 0.535 at 1% exact match against a 6.25% chance rate. Refitting a probe directly on the crossed data recovers a weak, scale-dependent signal (best 0.670 AUROC, 11.0% exact match). Only the same judge allowed to reason step by step moves (0.849, 74.4% exact match), and that arm is a single-prompt, single-seed, non-compute-matched positive control.
- A deployed policy guard cites the governing clause's list position 91 to 95% of the time yet changes its verdict on only 7.1% of cases when that clause is swapped for its permissive exact counterpart. **Citing the rule and adjudicating against it are separable.**
- Four of seven public compliance benchmarks are lexically degenerate, so they cannot adjudicate a rule-conditioned claim at all.
- Calibrate-once transfer is real but bounded: mean leave-one-distribution-out AUROC 0.728 against a 0.557 null and a 0.849 in-domain ceiling, with cross-family transfer collapsing to chance. The **direction** transfers; the **threshold** does not, and a fixed threshold blows false positives up to 77–94%. Transfer is also within family only.
- Used as a scorer, it beats random by 5.2 points on mechanically verified instruction-following responses and 11.5 points on judged regulatory advice, but a white-box suffix drives the verified pass rate to zero.

## Limits and open problems they name

First-party activation access only, so it is a self-monitoring tool rather than third-party auditing. The direction is a broad risk signal, not rule-specific composition. Thresholds need per-domain recalibration. A trained classifier on the same activations is slightly more accurate at every size tested, so the advantage is fitting cost, not accuracy. The readout is serialisation-sensitive — it collapses when the scored text ends on the rule rather than the case — and an adaptive white-box attack removes the selection gain. The paper also withdraws its own "ten pairs" framing in an appendix: the calibrate-once headline needs about ten pairs per source distribution, roughly a hundred to a hundred and sixty pooled, not ten in total. The calibration pairs are near-free but the layer and threshold searches each consume a labelled validation slice, which the earlier draft did not count.

## What we take from it

- **Method: the counterfactual battery is the reusable instrument.** Delete, shuffle and substitute the one input the method claims to use; if the metric does not move, the method was not reading it. Our probe entries (run 1062's red-teaming, run 1057's register test, run 1056's intervention) each demanded a version of this and this paper gives the cleanest protocol form: keep length identical, verify the test has power with a positive control that must move, and refit from scratch under every condition rather than perturbing a frozen model.
- **Warning: a reused pair of arms.** A budget-matched random-direction null and a lexical floor both belong beside any probing result we publish, and the paper's own shortfall is a useful illustration — its null (0.71) is far above chance, so reporting a raw 0.952 against 0.5 would have overstated the margin, and even against the correct null the pre-registered gate is not met.
- **Method: a crossed design removes a confound by construction.** Holding one input fixed and flipping the other leaves a detector free to read the flipped input's polarity, which is not the relation. Crossing both makes each text appear once with each label, so the confound is impossible and a lexical classifier provably scores chance. For us, when we claim a component reads a relation rather than a surface cue, the test is a crossed grid over the two inputs, not a single flip.
- **Warning: the sentinel-token confound.** Their score drops from 0.952 to 0.668 when the text ends on the rule rather than the case, and a single appended compliant-sounding sentence flips 72.4% of correctly flagged violations while moving the lexical baseline by 3.4%. A direction read at the final token is a measurement of *what sits at the read position*, and our own read-outs must state what occupies the final position and ablate it.
- **Method: the pre-registered floor is the discipline worth copying.** Committing the pass rule before running, and reporting eleven of twenty rather than relaxing the bar, is the shape our evaluation section should take — and the paper's own post-hoc discovery that a name-prefix filter silently dropped a baseline suggests the floor set should be assembled by an explicit list and counted.

## Tags

unit: direction
form: direction | probe
method: probing | ablation | steering | other
eval: ablation | prediction/simulation | faithfulness | benchmark | downstream-task
goal: safety/auditing | understanding | evaluation-of-methods
