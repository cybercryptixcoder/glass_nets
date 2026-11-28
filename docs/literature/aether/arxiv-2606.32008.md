# Surrogate Fidelity: When Can Open LLMs Explain Closed Ones?

- **Key:** arxiv-2606.32008
- **Authors / organisation:** Philippe Chlenski, Zachariah Carmichael, Ayush Warikoo, Chia-Tse Shao, Yingxiao Ye; Aobo Yang, Vivek Miglani, Nehal Bandi; Meta
- **Date:** 2026-06-30 (v1); v2 2026-11-20 read
- **Link:** https://arxiv.org/abs/2606.32008
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Mechanistic interpretability needs the weights, and the models that most need auditing are the ones that expose least — usually only the top few log-probabilities of the next token. So the field measures small open models and hopes the findings carry over to frontier systems. The authors want to replace that hope with a measurement, and they name it *surrogate fidelity*: how faithfully a measurement taken inside one model predicts the same kind of measurement in another. Their guide for what counts as a fair test is a least-privilege rule, that a claim about a target should need no more access to the target than the claim itself demands, and so some fidelity must be computable from top-K probabilities alone. The larger goal is to make "this mechanism explains that model" a falsifiable statement rather than a transfer of intuition.

## What they studied

Eleven models in four families: the Qwen 2.5 instruct models at 0.5B / 3B / 7B / 14B, Llama 3.1-8B plus three hosted Llama 70B-and-above models (called only as "closed"), GPT-4o and GPT-4.1, and Gemini 2.5 Flash Lite. Benchmarks are four classification tasks where a label is one or a few tokens: BoolQ, WinoGrande, ANLI R1-R3 and RACE. The unit of analysis is not a neuron or a feature but three scalar-or-vector *signals* per prompt: the log-odds of the label (a projection of the last-layer residual stream onto the unembedding difference), the change in those log-odds when a prompt segment is deleted (a leave-one-out attribution), and — for open models only — the perturbation vector itself and attention weights, aggregated to the same segments.

## How they did it

Everything rests on one algebraic observation: each token's log-probability is its logit minus a shared softmax normaliser, so subtracting two log-probabilities cancels the normaliser and leaves a linear projection of the normalised residual stream onto the difference of the two unembedding rows. Log-odds are therefore both exactly linear in the representation and recoverable from an API. That linearity carries over to interventions: the change in log-odds from an ablation is the same projection applied to the change in the residual stream, which decomposes into the perturbation's norm, the fixed readout norm, and the cosine between them. They then split prompts into system, passage and question segments (sentence- and word-level), delete segments one at a time and re-score, giving N+1 forward passes per prompt, and compare models pairwise by squared Pearson correlation of these stacked vectors (centred RV for multi-class pairwise log-odds), with prompt-cluster bootstrap intervals. On top of that they run four paired experiments: a per-layer version using the logit lens at every depth, a system-prompt perturbation using GEPA-optimised prompts, a floor-and-ceiling calibration, and a prompt-by-prompt case study between Qwen-14B and hosted targets.

## What counts as an explanation here

There is no circuit and no dictionary. The explanatory object is a *number attached to a segment of the input* — how much deleting it moves the model's decision — and the paper's contribution is a scaffolding of comparisons among such numbers rather than a model of the computation. They are explicit that attribution is "not a complete internal mechanism" and that the intervention is a stand-in for input saliency, not for the mechanism. The hierarchy — prediction, attribution, mechanistic, cross-level — is meant to be a graded claim: agreement gets progressively harder to satisfy, and each rung says something narrower about what transfers. Cross-level fidelity, an open model's attention scores predicting another model's attributions, is the rung that says whether looking inside a surrogate tells you anything about a black box.

## How they judged success

Five metrics, all squared-correlation agreement between model pairs on the same inputs: prediction, attribution, mechanistic (magnitude and alignment, plus attention under mean / max / rollout pooling), and cross-level. Because these are correlations, a value near zero is the default and a value near one is strong transfer; the authors anchor both ends properly, with a shuffled-attribution floor and a repeat-run ceiling, and they check robustness to metric choice (Spearman vs squared Pearson, prompt-centred vs pooled, length-controlled), to label subsets, to missing-label imputation and to segment granularity.

## What they found

Attribution agreement is far below prediction agreement, nearly everywhere: on BoolQ the pooled medians over all pairs are .718 for prediction against .451 for attribution (.669 and .404 for open-to-hosted), and prediction exceeds attribution in 55 of 55 pairs; across seven settings it does so in 360 of 385 pair comparisons, 93.5 percent. Within one gold label, prediction fidelity falls to .498 and .407 while attribution stays at .428-.429, and among prompts both models answer correctly but on the same label prediction is about .2 against attribution .508-.559 — so most of the pooled "models agree" signal is agreement about which answer is right. The mechanism for the gap is directional, not structural: perturbations move the residual stream by similar amounts (magnitude .843, though passage-sentence-only .599) but in unrelated directions (alignment .201, .137 on passage sentences). Attention is the surprise: attention patterns agree strikingly across models — mean-pooled .852-.950 on every benchmark, .904 on BoolQ, and even the tiny Qwen-0.5B attends like its larger siblings — while predicting another model's attributions hardly at all (median .002-.044; .003 on BoolQ). Max- and mean-pooling correlate with each other but rollout is nearly independent of both, so even the aggregation choice is not innocuous. The calibration is honest: the shuffled floor is .175 over all segments (driven by the question segment, .017 with question segments excluded and .017 on passage sentences) and the repeat-run ceiling is .913, so a median of .451 is a real but modest signal. The case study is the practical payoff: ranking prompts by how strongly the surrogate's own answer rests on one passage sentence, Qwen-14B names GPT-4o's most influential sentence 82 percent of the time on the top third against 47 percent on the rest (chance .29, word-overlap baseline .63), and the pattern holds for a smaller surrogate and six hosted targets; ranking by either model's confidence does not do this (surrogate confidence raises the match for 0 of 12 pairs). System-prompt optimisation raises prediction agreement about a quarter while attribution agreement stays at .092 and drops to .044 with per-model prompts, and prompts optimised for one model mostly do not help another (−1.4 percent mean accuracy change).

## Limits and open problems they name

Classification only — the log-odds trick collapses when there is no small label set, and open-ended generation is left as future work requiring new scoring functions. Attribution is measured by deleting text, which pushes inputs off-distribution and cannot see a mechanism that is not a function of input content. The main experiments are on one benchmark; the per-layer analysis uses single-token labels so the identity is exact and is restricted to a sub-sample. They name the possibility that their finding is post-training-specific, since label separation appears only in instruct models. The deeper open problem they raise is one of access: closed models that expose no log-probabilities at all are simply outside the framework.

## What we take from it

1. **A geometric identity worth stealing for a white-box model.** If the quantity you read is a difference of two logits, it is exactly a projection of the residual stream, and the effect of any intervention decomposes into perturbation norm times alignment. That turns "the explanation changed the answer" into two separately measurable factors, and it is how we should decompose our own readouts before claiming an intervention supports a mechanism.
2. **A measurement convention for cross-model claims.** Every transfer claim we make should quote the level it was tested at and the access it needed, and the prediction/attribution/mechanism ladder is a ready-made way to avoid the commonest overclaim — "its behaviour matches, so its mechanism matches."
3. **A warning about which internal signal looks most convincing.** The signal that agreed most across models and scales, attention, was the one least related to causal effect. High cross-model consistency of an observable is not evidence about computation.
4. **A cost-free way to condition a surrogate claim.** Their support-based prompt ranking costs one model's own attributions and no target access, and beats confidence ranking outright.
5. **Two habits to copy in reporting:** always print the shuffled floor and the repeat-run ceiling beside an agreement number, and always stratify by label before reading a pooled correlation.

## Tags

unit: direction | layer
form: direction | probe
method: ablation | attribution | probing | other
eval: ablation | benchmark | prediction/simulation | faithfulness
goal: evaluation-of-methods | understanding | safety/auditing
