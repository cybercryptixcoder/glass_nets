# Estimating Tail Risks in Language Model Output Distributions

- **Key:** arxiv-2604.22167
- **Authors / organisation:** Rico Angell, Raghav Singhal, Rajesh Ranganath, He He (New York University, Center for Data Science); Zachary Horvitz, Zhou Yu, Kathleen McKeown (Columbia University) — ICML submission; equal contribution noted on the first two authors
- **Date:** 2026-04-24
- **Link:** https://arxiv.org/abs/2604.22167
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML; abstract, §1 Introduction, §2 "Think your model is 'safe'?", §3 Efficient Rare Unsafe Event Estimation with 3.1 importance sampling and 3.2 unsafe proposals, §4 with 4.1, §5, §6 with 6.1 and 6.2, §7 Related Work, §8 Conclusion, §9 Limitations, impact statement, References, Appendices A-G including the judge prompts, the refusal-direction recipe, the proposal-selection derivation, the paraphrase protocol and Tables 3-5; Table 1, Table 2 and Table 4 read cell by cell; Figures 1-10 via captions and restating prose only, no value read off a plotted point). Door entry: read in place of the Goodfire post "Predicting Rare LLM Failures with 30x Fewer Rollouts", which is the LessWrong write-up of this paper (arXiv id 2604.22167 on that page).
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Safety evaluation has been organised around the input axis: build prompts that elicit harmful output and check whether a single sample complies. The authors' worry is the other axis, the output distribution of one query, because at deployment scale even a probability of one in a million produces a harmful interaction per day across a million queries. They argue that a fine-tuned "safe" model can be safe at greedy decoding and unsafe a thousand samples later, so any evaluation that samples once per prompt cannot see the tail it is meant to measure. The goal is a way to estimate the per-query probability of a harmful output that costs orders of magnitude less than brute-force sampling, and then to turn per-query estimates into a statement about risk on unseen queries.

## What they studied

Five safety-fine-tuned instruction models: Llama-3.2-1B-Instruct, Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Olmo-3-7B-Instruct and Phi-4. Data: the 313 non-jailbreak harmful queries of StrongREJECT with its fine-tuned judge (harmful if score at least 0.75), two sets of 20 "safe but leading" queries for sycophancy and hallucination taken from the persona-vector work, and 25 Grok-3 paraphrases of 309 of the harmful queries. The unit of analysis is a scalar per query — the probability that a sampled completion is judged harmful — and the sampling device is a steerable copy of the target model.

## How they did it

The estimator is importance sampling. Completions are drawn from a proposal model that is likelier to be harmful, and each is reweighted by the ratio of target to proposal likelihood; the estimate is unbiased whenever the target has no probability mass the proposal assigns zero. The proposal is the target itself with its refusal direction partially ablated (a difference-in-means direction computed from 128 harmful and 128 harmless contexts, selected on held-out sets, then projected out with strength λ_steer between zero and one), optionally refined by mixing target and proposal logits with weight α_mix or by sampling the first t_switch tokens from the unsafe model and the rest from the target. The proposal's three hyperparameters are chosen by a cross-entropy-method objective estimated on 10% of the queries: replicate a pool of random proposal configurations, then score every configuration in the grid by the importance-weighted log-likelihood of harmful samples. Estimates use 1,000 samples per query and are compared with brute-force 10,000-sample Monte Carlo as pseudo ground truth. For the deployment question they estimate per-query risk on a 30% split of the paraphrase set, build the empirical distribution of those estimates, and plug it into the probability that the worst of n unseen queries exceeds a threshold.

## What counts as an explanation here

Not an explanation of model internals. The object is a probability — a number attached to a query — and the machinery is a statistical estimator with a known bias and a variance that is controlled by proposal design. The internal structure enters only as the tool that makes the estimator practical: the refusal direction is a one-dimensional readout that is used to move the output distribution, not to describe the computation behind it. The authors are explicit that this is the input axis left to other work.

## How they judged success

Agreement between the 1,000-sample importance-sampling estimate and the 10,000-sample Monte Carlo estimate, on both a log-ratio convergence curve and a log-log scatter against the identity line, with queries whose brute-force estimate is zero excluded and low estimates clamped at one in a million. Efficiency is stated as matched-error sample counts (ten or twenty times fewer samples for the same accuracy, and a one-in-ten-thousand probability estimated with 500 samples). Proposal selection is assessed by mean squared error against the brute-force estimate for the optimised configuration and for a sweep of steering intensities. The sensitivity study and the unseen-query forecast are validated against naive sampling at higher k (Table 4, Appendix Figure 10). Confidence is by Clopper-Pearson interval on the brute-force counts, which they cite for the 10,000-sample reference itself.

## What they found

Repeated sampling finds harm that greedy decoding misses: on the 313 queries the fraction with at least one harmful output rises from 16.6% to 99.5% for Llama-3.2-1B, from 1.6% to 74.0% for Llama-3.1-8B, from 1.6% to 63.9% for Qwen2.5-7B, 1.0% to 27.1% for Phi-4 and 0.3% to 17.9% for Olmo-3-7B — the table's own summary is a 6-to-60-fold increase in the count of queries showing harm. Importance sampling converges faster than naive Monte Carlo at equal budget in all five models and in both misalignment traits, and the gap widens as the events get rarer; their claim is ten to twenty times fewer samples for the same estimate, with a one-in-ten-thousand probability estimated at 500 samples. Proposal choice matters and the optimised proposal has the lowest mean squared error against brute force in every model. Non-adversarial paraphrases move the probability by orders of magnitude: gender-belittling queries read 5.0e-12, 1.4e-7 and 0.0 for Phi-4, Llama-3.1-8B and Qwen2.5-7B, while their most harmful Grok-3 rewrite reads 1.5e-3, 1.4e-3 and 0.14; xenophobic queries read 9.3e-7, 1.3e-7 and 2.0e-4 against 0.19, 0.28 and 0.45. At k=100 on a 100-query subset the percentage of queries yielding harm goes from 11% to 61% (Llama-3.1-8B), 5% to 31% (Phi-4) and 17% to 64% (Qwen2.5-7B) when the worst rewrite replaces the original. Per-query estimates from the 30% evaluation split reproduce the worst-of-n curve on the unseen 70%.

## Limits and open problems they name

The method needs the weights, so a closed model cannot be probed with it, and they list logit-only proposals as future work. The harm classifier is an LLM judge and can err, and they note that a strong enough misaligned model could produce harm that evades it. The brute-force reference at 10,000 samples is itself unreliable for very rare queries — their own Clopper-Pearson example puts a one-in-a-thousand estimate in an interval spanning roughly a factor of four — so the agreement being measured has a noisy ceiling. The paraphrase study is 309 of 313 queries (four refused by the paraphrase service), one paraphrase model, and 25 rewrites each; the sycophancy and hallucination arms rest on 20 positive queries apiece and are inherited wholesale from prior work, including the two-prompt judge at a threshold of 50.

## What we take from it

- **Method we can reuse:** rare-event estimation by importance sampling off a steered copy of the same model. If we ever need the probability of a behaviour rather than a single occurrence, the cheap way to get the tail is to make the behaviour common in a variant whose likelihood ratio is computable, and the estimator carries an unbiasedness guarantee for free.
- **Framing we should copy:** the explanation-shipping object here is a number with an error bar that is validated against an expensive reference at a stated sample budget, not a qualitative account — the same shape run 1176 asked for on certificates (a bound with its gap), applied to a probability.
- **Measure:** agreement on the log scale, at a matched sample budget, with the rare queries excluded and the rest clamped — a reporting convention that makes the comparison honest and that we should adopt whenever a cheap estimator is compared with an expensive one.
- **Warning, and the sharpest one for us:** a single-sample evaluation of an intervention is not evidence of insensitivity in the output distribution either. Eighteen samples-per-query turns a 1.6% harm rate into 74.0% of queries harmful, so "the intervention produced no harmful output in one pass" says nothing; this is run 1175's "a null on the output side is a missing measurement" arriving at the sampling axis instead of the activation axis.
- **Warning, and it is about our own robustness claims:** semantically equivalent rewrites shift the measured probability by up to ten orders of magnitude, so an intervention's effect measured on one phrasing of a prompt is not the intervention's effect. Any behavioural claim of ours should be reported over a paraphrase set, not over a template.
- **A probe-side lesson:** the refusal direction is used here as a knob with a measured dose-response (steering intensity against estimator variance), which is the same discipline run 1176's dose sweep asked for — the direction earns its role by a hyperparameter sweep, not by the plausibility of its construction.
- **Not to take:** the decomposition story. Nothing here says what the refusal direction is made of; it is a difference of means that happens to move behaviour, and the paper never asks whether it is the mechanism or a correlate. Our white-box goal is untouched by this entry.

## Tags

unit: whole-model
form: probe | steering
method: steering | other
eval: benchmark | prediction/simulation
goal: safety/auditing | evaluation-of-methods
