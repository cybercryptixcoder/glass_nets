# SAE-StatSteer: Statistical Consensus Feature Selection for Optimization-Free Activation Steering

- **Key:** arxiv-2607.19364
- **Authors / organisation:** Oshayer Siddique, J. M Areeb Uzair Alam, Md Jobayer Rahman Rafy (equal contribution), Syed Rifat Raiyan, Hasan Mahmud, Md Kamrul Hasan — Systems and Software Lab, Islamic University of Technology, Dhaka
- **Date:** 2026-11-26 (v3; v1 2026-06-05)
- **Link:** https://arxiv.org/abs/2607.19364
- **Kind:** paper (Findings of EACL 2027)
- **Read from:** full text of the v1 HTML build — abstract, Sections 1-6 including Limitations and Ethical Considerations, Appendices B (sample size, pair provenance, the six filter conditions, the Fisher-LDA derivation), C, D, E, F, J (baseline table), M (per-feature statistics), N (per-configuration statistics); references skimmed for attribution; the layer-by-strength heatmap and Pareto plot read through captions only, no value taken off a plotted cell
- **Relevance to us:** 2 (useful)

## What they wanted, and why

SAE-based steering methods have piled up optimization choices — trained classifiers over the feature space,
gradient refinement of the resulting vector, an LLM judge to filter features — and each choice is another
untested degree of freedom that a reviewer can attack. The authors ask how far a purely statistical,
non-optimized pipeline gets: rank sparse features by ordinary effect-size statistics, build the direction from
the decoder rows they point at, and stop. The larger goal is methodological, not mechanistic: they want a
transparent baseline that every remaining threshold is written down for, so that optimization-based methods have
to beat something auditable rather than something they themselves tuned. A second goal emerges from the sweep
itself — to report steering over the whole layer-by-strength grid rather than at one chosen layer, because they
suspect the single-layer headline has been hiding how localized useful steering actually is.

## What they studied

Three Gemma decoder-only models: Gemma 2 2B (26 layers, width 2,304), Gemma 2 9B (42 layers, 3,584) and Gemma 3
4B (34 layers, 2,560). Four behavioural domains — sentiment, morality, political polarity, logic — each with 800
topic-matched contrast pairs built from public benchmarks (IMDB, ETHICS, TwinViews-13k, LogicBench) plus
LLM-generated counter-sides for the two synthetic domains. Public Gemma Scope JumpReLU SAEs of width 16,384
hooked at the post-MLP residual stream of the probed layers. The unit of analysis is a **set of selected SAE
features, their Cohen's-d weights, one layer and one strength**, evaluated on 100 held-out prompts per domain;
the steering direction itself is a weighted sum of decoder rows.

## How they did it

For each text they encode the residual at the probed layer, max-pool over tokens to one 16,384-dimensional sparse
code, and take the log of one plus that code to tame the heavy tail. On those vectors they compute three
rankings per feature — an ANOVA F, a KSG nearest-neighbour mutual information, and Cohen's d — after debiasing
the MI against 100 label permutations. A feature must clear six fixed conditions before entering consensus: it
fires on at least one percent of samples, its d is positive, the lower end of a bootstrap interval for d stays
above zero, the standardized effect is at least 0.2 (a floor the authors lowered from the psychology default of
0.5 because the candidate pool collapses otherwise), the MI bootstrap coefficient of variation is under 0.5, and
at least one of the three tests survives Benjamini-Hochberg at five percent. Survivors are combined by an
unweighted Borda count with a two-tier rule: top-300 on all three statistics first, top-300 on exactly two second.
The top 16, 24 or 32 features are weighted by their d, lifted through the SAE decoder into one residual direction,
normalized, and injected at the last token position scaled by the residual's own norm times a strength swept over
nine values from 0 to 2. A multi-layer arm picks two or three layers whose best strength is both positive-shifting
and quality-non-negative, weights them in proportion to their effect, and applies a shared total budget capped at
one. Evaluation uses 100 held-out prompts per domain, temperature 0.2, 200 tokens, and three frontier LLM judges
in randomized A/B order scoring five dimensions — primary, relevance, richness, coherence, factuality — with human
adjudication only on disagreements.

## What counts as an explanation here

A **feature dictionary entry set plus a steering direction**, auditable end to end: the reader can see which
feature indices were selected, why each passed, and what weight it carries. Nothing about the model's computation
is explained and the authors say so — the selection is a statistical association test, not a causal one, and they
list per-feature ablation or patching as the missing causal step. The explanation is of an intervention's
reliability, not of the behaviour: the real object of interest is the **clean-success** measure, which asks
whether a generation moved the target and simultaneously stayed relevant, rich and coherent.

## How they judged success

Three headline readings per configuration: the mean primary-score delta against the unsteered baseline, the mean
quality delta over relevance, richness and coherence, and the **clean-success rate** — the share of prompts where
the primary score rose and relevance reached 7, richness 4 and coherence 4 on the ten-point scale. A raw success
rate (primary rose) is reported beside clean success precisely to price the gap. Ground truth on its own honesty:
a per-configuration statistical suite (bootstrap intervals, paired t, Wilcoxon signed rank, sign test, all
Benjamini-Hochberg corrected over the 344 configurations), Spearman correlations across the grid, a robust OLS
regression with quadratic terms on strength and depth, effect sizes, and a three-way Pareto frontier over primary
delta, quality delta and clean rate. Four dense single-vector baselines — CAA, RepE, the top principal component
of the class-mean difference, and ITI — run under the same judge protocol, plus a six-condition-free variant is
not run.

## What they found

The strongest single reading in the whole sweep is logic on Gemma 2 9B at layer 19 with strength 0.1: a primary
delta of +1.16, with all 24 of that layer's positive configurations positive and a bootstrap interval of +0.33 to
+1.96. But the paper's own aggregate is much flatter than that cell suggests — model-level positive-configuration
rates of 46.6, 64.1 and 50.8 percent, mean primary deltas of -0.014, +0.121 and +0.013. Clean success is where
the picture turns: best-cell clean rates run from 7.0 to 34.7 percent, and the raw-minus-clean gap is 4.1 to 28.0
percentage points per cell, with repetition and incoherence — not failure to move the attribute — the modal
failure in every domain (44.7 to 58.8 percent of failed generations pooled). Against the dense baselines the
sparse route wins on both improvement-oriented domains in all three models (e.g. logic 36.0 versus 28.0 for the
best dense baseline on 9B) while dense vectors lead on the two polarity domains, which the authors read as polarity
being a low-dimensional saturated signal a dense mean vector already captures. Layer and strength are not
universal: rank correlation between relative depth and primary delta is -0.005 and between strength and delta
-0.017, both with p above 0.8. Multi-layer composition beats the best raw-shift single layer on raw delta in only
3 of 12 cells, but lifts clean success on 9B logic from 24 to 31 percent while keeping quality essentially flat.
Under the strict joint criterion no single configuration among the 344 survives, which the authors report
plainly and attribute to tied ordinal judge scores and the multiple-comparison burden.

## Limits and open problems they name

Selection is correlational, and the causal step is deferred. Three Gemma models of one family, English only, one
behaviour per vector, no compositional steering. Human adjudication covers only judge disagreements, so a shared
judge miscalibration would pass through the agreed votes untouched. Tied ordinal scores leave no configuration
FDR-significant on its own, and the authors offer finer-grained scoring as the remedy. The dense-vector comparison
is run, but no random-direction arm at matched norm, and no arm that skips feature selection entirely while keeping
the same decoder-lifting step — so the contribution of the six-condition filter over "just take the top-d
features" is not isolated.

## What we take from it

- **Measure, and it is the one to port directly: report a quality-conditioned success rate beside the raw
  behavioural rate, with the gap in percentage points stated per cell.** The 4.1-to-28.0-point spread here is the
  folder's cleanest demonstration that raw success systematically overstates usable control, and it costs one
  extra conjunction over metrics we already compute.
- **Method, portable: a selection pipeline whose thresholds are all declared and whose ranking statistics are
  deliberately non-overlapping.** The useful part is not Borda but the argument structure — show the three
  statistics' blind spots (table M12 in the paper's terms), show their pairwise rank correlations (F and |d| at
  0.87 to 0.99, MI against F at 0.27 to 0.80, which is the only genuinely independent source), and let consensus
  earn its place. Mechanical rule: **any consensus or ensemble ranker we build shows the correlation matrix of
  its members, because two near-duplicate rankers plus one real one is not a three-way vote.**
- **Warning, and it is a comparator discipline the folder needs:** the paper's headline "+7 points clean success
  from multi-layer" is measured against the **raw-maximum** single layer; against the stricter reference it
  chooses — the best quality-positive single layer — multi-layer's clean advantage is 0.09 in that same cell and
  it wins clean success in only 3 of 12 cells, all on logic. Both numbers are printed. Mechanical rule: **a
  composite or multi-site intervention is compared against the best single site under the same quality filter,
  not against the raw maximum, and both comparisons are printed because they order the methods differently.**
- **Warning, and it arithmetically deflates its own universality claim:** the regression of primary delta on model,
  domain, strength and depth — with quadratic terms — explains an R-squared of 0.110, and the significant terms are
  the model and domain fixed effects, not strength or depth. So "layer and strength are non-universal" is shown by
  near-zero correlations, while "which configuration will work" is mostly a function of which model and which
  domain. Mechanical rule: **when we claim a setting is not universal, we also report what does explain the
  variance, because a near-zero correlation for the variable of interest is compatible with the outcome being
  almost entirely determined by a variable we are not steering.**
- **Shortcut: a cheap null the folder keeps asking for is sitting in this paper's own appendix and is not run.**
  The MI ranking is debiased against 100 label permutations, and that permutation machinery would answer the
  remaining question — whether six conditions plus consensus beat top-k by raw effect size — for almost nothing.
  Our own selectors should carry a permuted-label arm as a matter of course.

## Tags

unit: feature | direction
form: dictionary | steering
method: SAE, probing, steering, decomposition
eval: downstream-task, human-rating, ablation, benchmark
goal: control/editing, evaluation-of-methods
