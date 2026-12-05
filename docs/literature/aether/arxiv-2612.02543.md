# Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation

- **Key:** arxiv-2612.02543
- **Authors / organisation:** Santiago Rivadeneira Quintero, Denys Pushkin, Emmanuel Abbe (EPFL)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02543
- **Kind:** paper (workshop TAE — Trust-AI-Eval, "Can We Trust AI Evaluation?")
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
Most LLM math benchmarks score a model by whether its boxed final answer matches the reference, and silently assume that reaching the right answer implies the right reasoning.
The authors treat that assumption as a construct-validity claim — a bridge between the cheap protocol (extract the answer, compare) and the expensive thing people think it reports (reasoning ability) — and set out to test whether the bridge holds.
On olympiad-style pools it plainly does not: a model can reach the correct answer through a recalled pattern, brute enumeration, a standard ansatz, or special-case extrapolation and never produce a valid derivation.
They name the failure handwaving and want a measurement that makes it visible instead of invisible.
The larger product is a protocol someone can point at any candidate pool and use to build a benchmark whose answer-only score is hard to win without solving — reproducibly and cheaply, in place of expert manual curation like GPQA Diamond's.

## What they studied
No internal model structure at all — the unit of analysis is a *problem* inside a benchmark, and a *model's response* to it.
Two artifact families: a pool of olympiad candidates sampled from the NuminaMath-1.5 olympiads and olympiads_ref subsets (word-only, non-multiple-choice, stratified by answer type), and an external control, AIME 1983–2024.
Eight "comparable-tier" target models held out from the filtering stages: Claude-Haiku-4.5, Claude-Sonnet-4.5, Command-A, Llama-3.1-8B, Llama-3.3-70B, Mistral-Small-3.2-24B, Nova-Pro-v1 and Qwen2.5-72B (open-weight 8B to 111B plus commercial models of undisclosed size).
Three weak canaries (GPT-3.5-turbo, Llama-3-8B-instruct, Qwen-2.5-7B-instruct) and three judges (GPT-5.4, Gemini-3.1-Pro, Qwen3-235B) do the filtering and grading.
Two disjoint construction runs of 1,000 and 3,000 candidates are used both to build and to replicate.

## How they did it
Stage one, a guessability pre-filter: a single classifier model receives each problem text and a rubric of five ways an answer can be reached without the intended reasoning — the answer lives in a tiny or heavily reused set, a textbook opening move suffices, enumeration is cheap enough to finish, an object is exhibited but its optimality is unproven, or a few special cases are extrapolated — and labels the problem easy-to-guess if any one of those applies at medium confidence or above.
Stage two, a weak canary: three small models are prompted in direct-answer mode (no chain of thought requested) for eight samples each at temperature 0.7, and a problem is dropped if *any* of the twenty-four sampled answers is correct — the logic being that a weak model reaching the answer shows the answer is reachable without olympiad reasoning.
Stage three removes geometry problems, because many solution templates break a single fixed rubric.
Everything surviving is then evaluated on the eight held-out targets: each produces one greedy solution, an answer checker decides whether the final answer matches, and independently a rubric is written *once per problem from problem plus reference solution only, before any model solution is seen* (a deliberate anti-drift choice), against which a three-judge panel scores. Solution-correct is the conjunction of the three-judge mean exceeding six and a half on a zero-to-seven scale and the answer being right.
The per-problem gap is answer-only accuracy minus solution-correctness accuracy across the target set; the normalized version divides by answer-only accuracy and is averaged per model rather than taken as a ratio of pooled columns.
A final guard drops problems whose more permissive rubric-only rate exceeds its answer-only rate, on the reading that those are grading noise or a mislabeled reference rather than genuine handwaving.
The pipeline is deliberately kept cheap: expensive target self-sampling and strong-tier re-derivation stages were built, measured and discarded (see ablation below).

## What counts as an explanation here
Not an explanation of a network — an explanation of a *measurement*, and its failure.
The form of understanding is a per-problem deficit between two operationalizations of the same word ("correct"), a construction rule that uses that deficit as a filter, and a headline number with a bootstrap interval.
It is explicitly partial and explicitly aggregate: the gap says a right answer arrived without a demonstrated derivation, but not how any individual answer was obtained, and the canary hit is a uniform screen, not a per-item diagnosis.
Its predictive claim is narrow and testable: on the filtered pool, answer-only accuracy will over-credit by roughly half of what it over-credits on the same-model-set AIME control, and this ordering of pools will reproduce on data the filter never saw.
The authors also write out their own claim/assumption/scope triple in the introduction and again in an appendix, which is a rare and welcome form for a benchmark paper.

## How they judged success
Headline: the relative verification gap — per-model answer-only minus strict solution-correct, divided by answer-only, averaged over the eight targets — with a thousand-resample bootstrap over problems while holding the model set fixed.
Controls, each aimed at a different confound: (a) a same-model-set AIME 1983–2024 control on a stratified 210-problem subset from the same eight models and the same protocol, so the pool is what changes, not the grader; (b) the removed easy-to-guess pool evaluated with the same models, so the filter's effect is visible as a third arm rather than inferred; (c) two disjoint runs at threefold scale, as a built-in replication; (d) threshold and aggregator sensitivity (strict cutoffs of five and a half, six, six and a half; lenient versus strict); (e) triple-judge calibration against 200 human-graded IMO-GradingBench examples, with Pearson, Cohen's kappa at two cutoffs, and mean absolute error; (f) Fleiss kappa between judges; (g) a dual-judge guessability consensus rerun; (h) an embedding-based near-duplicate audit against AIME, MATH-500 and OlympicArena; (i) an unchanged-pipeline rerun on OlympiadBench as an external pool; (j) the costly stages tested and rejected on a cost-per-retained-problem basis.

## What they found
The central number: on the 881 released problems, the eight held-out models show a relative verification gap of 21.4 per cent (bootstrap interval 18.2 to 24.6), against 41.74 per cent for the same eight models on AIME — a difference of about 20 points whose interval excludes zero, and a ratio of 0.51 whose interval also excludes one.
The two disjoint runs land 0.8 and 1.0 points apart (20.8 and 21.0), which is 0.21 points apart after the paper's own scale comparison at threefold size.
The separation the filter buys is the more interesting number: the removed easy-to-guess pool carries a relative gap of 48.9 per cent, so the filter cuts it by 27.5 points, and the unfiltered NuminaMath evaluable pool sits in between at 37.9 — a 44 per cent relative reduction at fixed source.
Their demonstration that this is guessability and not just difficulty is the cleanest single argument in the paper: from removed pool to kept pool, answer-only accuracy collapses from 42.0 to 30.3 per cent while graded-solution accuracy barely moves, 23.1 to 24.1. A difficulty filter of the same strength would have dragged both down together.
Per-model gaps span 15.4 (Claude-Haiku-4.5) to 24.6 (Command-A) and all eight sit under the AIME baseline.
An unexpected shape shows up in the per-model table: the strongest answer accuracy goes with the smallest gap, and the weakest model (Llama-3.1-8B, under five per cent answer accuracy) has a gap of about 23, so relative guessability at this tier is roughly flat across capability — handwaving does not fall away as the model improves, which is the result I would flag to anyone who assumed it would.
Judge validation is honest about its own ceiling: the three-judge mean earns a correlation of 0.82 and kappa of 0.68 against human graders at the mid cutoff, worse pointwise than the best single judge (0.835, 0.688) and bought back as robustness to per-judge drift; the per-judge medians differ by two points and the score distribution is sharply bimodal with a trough in the middle.
On OlympiadBench, run through unchanged, the easy pool shows 29.2 per cent against 11.8 on the kept pool with disjoint intervals — the same ordering at lower magnitude — while a university-level STEM set outside the calibrated scope shows no separation (10.7 against 12.2, overlapping), which is reported as an absence of effect rather than equivalence.
The rejected ablation is worth its own sentence: adding target self-sampling and strong-tier re-derivation yields 134 problems with a *worse* gap of 36.8 per cent at roughly eight times the cost per retained problem, because occasional lucky correct answers from the targets remove genuinely hard problems.

## Limits and open problems they name
Size: 881 problems, a 24 per cent yield, argued to be the price of the property rather than a defect.
Tier: only comparable-tier targets — frontier reasoning-trained models are left untested, so the whole result is calibrated to the tier the filter was built for.
Scope: non-geometry English text olympiad problems only; geometry is about a quarter of candidates and is excluded because templates break rubric grading; multilingual and multimodal are out.
The guard's circularity is disclosed: the eight evaluation models are held out of the three upstream filters but do read into the final negative-gap step, and the authors print the guard-free headline (20.0 against 21.4) so the selection-free number is on the record.
Evasion: released canaries and rubrics can be optimized against, and the mitigation is deferred to a periodic refresh and a private holdout.
The near-duplicate audit is bounded by what an embedding captures — paraphrased problems can evade it and surface-similar but distinct problems can trip it — and the thresholds are admitted heuristics.

## What we take from it
**(a) A cheap proxy is a *different construct*, and the gap between proxy and gold standard is itself the measurement.** This is the entry's transferable idea, and they close on it themselves: whenever a cheap stand-in (a matched answer, green tests) and an expensive ground truth (a full derivation, a careful code review) can come apart, that coming-apart is constructible into a benchmark. For us: our probe and readout claims are proxies for internals we do not observe, and the honest artifact is not only the probe score but the measured divergence between the proxy and a more expensive check, reported per item where possible and in aggregate where not.
**(b) A filter is validated by showing which of its two channels it moved.** The answer drops while the solution accuracy holds, and that pair — not the headline — is what distinguishes a guessability filter from a difficulty filter. For us: whenever we filter or select examples for a probe, we report how the statistic moved on both the shortcut channel and the intended channel; a filter that lowers both is a difficulty filter wearing a different name.
**(c) Filtering on the mechanism you are trying to remove, using deliberately weak solvers, is a cheap sufficient-condition screen.** Any-hit from twenty-four direct-answer weak samples is a one-sided test: it can only find shortcuts, never certify their absence, and the paper says so (assumption ii, high recall on weak guessability). For us: build screening with instruments weaker than the thing being tested, and state the screen's directionality — a screen that can only be permissive or only be conservative, never both, so that its error mode is known.
**(d) Rubric-before-solution is the anti-contamination move for any LLM judge.** Generating the scoring rubric from problem plus reference alone, before seeing a candidate response, removes the path by which a judge grades toward whatever solution it just read. For us: any language-model judge scoring our probe outputs is given its criteria fixed in advance from the reference, not co-produced with the output being scored.
**(e) Cost per retained item belongs beside every filter's quality number.** The eightfold more expensive pipeline produced a worse benchmark. For us: any selection or curation step we run is priced per item it keeps, not per item it scans.
**(f) Report the selection-free variant of any selection-driven headline.** The guard adds 1.3 points and the authors publish both numbers. This is the folder's third entry in a row where the honest move was to print the number without the selection and let the reader see the delta.

## Tags
unit: whole-model
form: benchmark
method: other
eval: benchmark | human-rating | downstream-task | prediction/simulation
goal: evaluation-of-methods | science
