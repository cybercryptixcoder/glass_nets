# Do Language Models Align with Brains? Prediction Scores Are Not Enough

- **Key:** arxiv-2605.14025
- **Authors / organisation:** Xiao Jia (sole author); School of Artificial Intelligence, The Chinese University of Hong Kong (as printed in the body author block)
- **Date:** 2026-05-13
- **Link:** https://arxiv.org/abs/2605.14025
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
Brain-language model comparisons in NeuroAI usually treat a held-out neural prediction score as evidence
that a model's representations capture brain-relevant computation. The author argues that this inference is
unlicensed: a high-dimensional predictor can win because of stimulus timing, lexical frequency, temporal
autocorrelation or sheer dimensionality rather than because it implements anything. The paper therefore turns
the question from "does the model predict" into "what would a model have to survive before a structural or
mechanistic claim is allowed", and then runs that standard over a fixed, pre-built analysis set. The larger
goal is a reusable evidence architecture in which a future positive claim can be localised to the specific gate
it newly satisfies, instead of being asserted from an aggregate score.

## What they studied
Four evidence levels over derived neural and model artifacts from three primary datasets: Brain Treebank
(10 subjects, 26 subject-run units, 248 brain units), Podcast ECoG (9 subjects, 9 subject-run units, 235 brain
units) and MEG-MASC (11 subjects, 84 subject-run units, 257 brain units). Narratives and LPP multilingual are
retained as secondary or exploratory, Learning Brain is validation-only, and NaturalStories is excluded from
primary neural evidence on a source-chain audit. The model side is a locked store of frozen features from
DistilGPT-2, GPT-2, GPT-2 Medium, Pythia-160M, Qwen2.5-1.5B-Instruct and Qwen3-1.7B - no new extraction was
performed. The unit of analysis is the row: a model-layer/mechanism x neural-target x dataset x time-window
candidate, decided by a conjunction of gates.

## How they did it
The framework (L-PACT) is a hierarchy of four gates plus two qualifying conditions, combined as a product
rather than a sum so that no single strong score can compensate for an unmet one. Level 1 (predictive) requires
the held-out score to beat both a nuisance baseline and the best of nine severe controls - random features of
matched dimensionality, autocorrelation-matched random features, circular shifts, sentence-reset and
reversed-context features, layer-label permutation, token-order shuffle and within-story block shuffle. Level 2
(relational) builds a profile for each brain unit over its relations to all other units and a matching profile
for each model layer, and requires the real profile similarity to beat the best control profile under identical
unit ordering. Level 3 (mechanism stripping) removes six named mechanisms - surprisal, semantic transition,
dependency integration, syntactic boundary, discourse boundary, context update - by zeroing, residualising
against the mechanism scalar, projecting out the mechanism direction, ablating layers, resetting or reversing
context, and demands a matching-target deficit larger than nonmatching ones. Level 4 (reliability-bounded)
divides model scores and model-minus-control deltas by a brain-brain reliability estimate from split-half,
run-to-run, subject-to-subject or session-to-session data. Ridge encoding with blocked cross-validation is used
wherever scores are recomputed, with lag, penalty and PCA dimensionality selected inside the training split only.
Because a fully negative outcome is uninterpretable if the assay cannot return a positive, six positive controls
are run first: brain-brain reliability, brain-as-model profiles, profile order shuffles, low-level word-onset and
word-rate gates, WAV-derived acoustic envelope gates, and a deterministic implanted-signal simulation on synthetic
data. Sensitivity analyses vary the thresholds, remove control families one at a time, and drop datasets one at a
time.

## What counts as an explanation here
Not a description of a mechanism, but an audit standard: a row is "alignment" only when it survives severe
controls, reproduces cross-unit relational structure, shows selective necessity under mechanism stripping, and
approaches a measured reliability bound. The output is a decision table with a controlled vocabulary of nonpassing
labels (nuisance-explained, severe-control-explained, control-explained, no-predictive-candidate, stripping-no-effect,
nonspecific-feature-degradation, diagonal-not-dominant, insufficient-coverage, insufficient-brain-ceiling,
diagnostic-only). It is explicitly partial and negative-capable: an apparent positive is converted into a named
control explanation rather than being ranked. What it predicts is the outcome of the audit itself, not the network's
behaviour.

## How they judged success
The conjunctive gate product; a configured minimum brain-brain reliability of 0.1; a fraction-of-ceiling threshold
swept over 0.10, 0.25, 0.50 and 0.75; bootstrap 95 percent intervals at the dataset aggregation level; threshold-
sensitivity grids, control-family ablation and leave-one-dataset-out checks. Assay validity is judged before model
validity, by six positive controls that do not alter the real decisions.

## What they found
Assay controls pass: all 108 valid brain-brain reliability rows exceed the 0.1 minimum (median split-half 0.9998 for
Brain Treebank, 0.9915 for MEG-MASC, run-to-run 0.3494 for Brain Treebank); Brain Treebank brain-as-model run-to-run
profiles pass the relational gate with a mean delta of 0.254 and bootstrap interval 0.228 to 0.301 over 744 of 864
row-level comparisons; Podcast ECoG subject-to-subject profiles do not pass (0.023, interval -0.015 to 0.053);
the implanted-signal simulation passes all four gates (integrated positive control 1.0000). Real models pass none.
Of 146 integrated rows, all 146 are control-explained (6 Brain Treebank, 134 MEG-MASC, 6 Podcast ECoG), and every
gate column in the summary table is zero. The negativity is not an absence of upstream signal: 35 predictive-control
rows have a positive raw Pearson score, 196 improve on the nuisance baseline, 1,224 relational rows have positive raw
profile similarity, 2,710 have positive raw stripping deltas (with 1 of 300 double-dissociation diagnostics passing),
and 809 rows reach at least a quarter of the reliability ceiling before the control delta is applied. The controls that
most often win are circular-shifted features, random matched-dimensionality features, autocorrelation-matched random
features and layer-label permutation. Sensitivity is stable: removing any single severe-control family creates no
integrated positive (removing circular shift raises predictive positive deltas to 12 of 414 and passing stages to 4 of
414, median delta -0.010, integrated still zero), only the nuisance-only rule produces a positive median predictive
delta (0.070, 243 of 414 passing, integrated zero), and no fraction-of-ceiling threshold produces a control-surviving
row (0 of 2304 at every threshold). Leave-one-dataset-out gives the same decision. The author notes that the strongest
biological control has a very different uncertainty profile from the model-facing one - the latter collapses to
single-unit intervals after full gate closure, which is reported as a coverage limitation rather than precision.

## Limits and open problems they name
The result is bounded to a locked derived-artifact set, its preprocessing and six small models; larger and
instruction-tuned models are excluded by inclusion criteria or by missing validated feature rows, and adding them
would turn a bounded evidence-standard evaluation into an open-ended sweep. Coverage is uneven across levels -
relational deltas are concentrated in MEG-MASC because that is where matchable model-feature and brain-unit grids
exist. Controls are severe but not exhaustive; some reliability modes are unavailable for some datasets. Conservatism
has a cost the author states plainly: severe controls can absorb variance that partly overlaps real language-related
structure, and the conjunctive gate converts partial evidence into a negative label, so the framework should be read
alongside the exploratory tables rather than as a filter for discarding subthreshold observations.

## What we take from it
A framing and a measure, chiefly a warning. First, the four-level ladder is the starkest statement on file of the
rule the folder has been converging on: a prediction score is level-1 evidence and nothing more. Second, the paper's
positive-control discipline is the reusable object - before reporting that nothing passed, it proves each machinery
component can pass on data where the answer is known (brain to brain, brain as model, implanted signal), including
showing a *ceiling* on how well one brain predicts another. Third, the concrete control list is a template our own
readout reports can copy row for row. Two caveats we should carry into our own use of it: this is a reanalysis, not a
preregistered test - the gates, thresholds and control families are chosen by the same author who then reports the
outcome, so the threshold sweep and the control-family ablation are doing work that preregistration would otherwise
do; and the assay controls run at the source/dataset level while the real decisions are at the row level, so the
"assay can detect structure" claim is slightly broader than the row-level statistics it guards. Neither undercuts the
negative result, but both are the kind of asymmetry our model should report explicitly when we borrow the design.

## Tags
unit: layer | whole-model
form: description | graph
method: ablation | probing | other
eval: ablation | faithfulness | prediction/simulation | human-rating
goal: evaluation-of-methods | understanding
