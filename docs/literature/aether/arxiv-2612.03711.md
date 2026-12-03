# How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies

- **Key:** arxiv-2612.03711
- **Authors / organisation:** Ran Chen, Xinyang Deng (corresponding), Qianli Zhou, Wen Jiang, Yubo Huang; School of Electronics and Information, Northwestern Polytechnical University
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03711
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Unlearning methods for language models are usually judged by two things: does the target behaviour go away, and does everything else stay intact. The authors point out a third thing that neither check catches. The correct target for unlearning is not "score zero" — it is the behaviour of a model retrained from the same base on the retain set alone, and that model may still prefer the target content strongly because of pretraining knowledge or the prompt context. So an unlearning run can drive the target preference *past* that reference point and keep going, widening the distance again on the other side while overall utility looks fine. They call this over-unlearning with distributional overshoot, and distinguish it from the better-known utility collapse, where the model stops answering anything. Their goal is to make the retain-only model's behaviour on the forget set an explicit target that can be estimated cheaply and used to regulate training.

## What they studied

Two unlearning benchmarks — TOFU (Forget05, with Forget10 transfer reported in appendices) and MUSE-News — on Llama-2-7B-Chat, Llama-3.1-8B-Instruct, and for MUSE the officially released Llama-2-7B target and retain-only checkpoints. The unit of analysis is the **output distribution** of a whole model: the per-question Truth Ratio distribution on TOFU and the Min-40 NLL ranking of forget passages against holdout passages on MUSE. No internal state is inspected; the object is the behaviour of a full model compared with the behaviour of another full model.

## How they did it

The setup defines four models from one base: the full model fine-tuned on forget plus retain, the retain-only model fine-tuned on retain alone, an unlearning trajectory started from the full model, and a proxy reference. The gap between an unlearning checkpoint and the reference is a distance between behavioural observations taken on fixed forget examples; with the Truth Ratio as the observation and the Kolmogorov–Smirnov distance as the metric, the gap splits into two one-sided terms, one measuring deviation toward stronger target preference and one toward weaker, so insufficient unlearning and overshoot are the two directions of one quantity.

The reference is built by LoRA Reference Construction: freeze the base, LoRA-tune it on the retain set only, and take the predicted distributions from three late checkpoints of that single run, mixed by equal averaging over the vocabulary. The authors hypothesise that the low-rank update carries the main behavioural change caused by seeing the retain data, so a LoRA run is a cheap stand-in for full-parameter retain-only retraining.

Two controllers then use the proxy. Reference-Guided Early Stopping monitors the gap at scheduled checkpoints of an ordinary trajectory, keeps the checkpoint with the smallest gap seen so far, stops after a fixed number of evaluations without improvement, and returns the best checkpoint rather than the last. Reference-Guided Distillation trains the full model as a student of the proxy: a KL term pulls the student's full-vocabulary distribution at each answer-token position toward the teacher's, plus a cross-entropy retain term. Both controllers are evaluated against a base-model reference (same selection rule, no proxy), against the final training step, and against an oracle that picks the best evaluated checkpoint using the true retain-only model.

## What counts as an explanation here

It is a **behavioural reference**, not a mechanism. The explanatory object is a target distribution on the forget set produced by a cheap stand-in model, plus two one-sided distance terms that say in which direction a checkpoint has drifted. It is explicitly partial: the paper is careful that the proxy is an approximation that *cannot* be assumed to stand in for the model itself for generation. Nothing is predicted about internal units, and no per-input forecast of how far a given example will move appears.

## How they judged success

Reference quality: FQ on TOFU (a KS-based p-value scaled by 100, higher better) and PrivLeak / PrivLeak* on MUSE (signed and pairwise-absolute ranking discrepancy against the retain-only model, lower better), compared across a base reference, single LoRA members, a three-seed mixture, the default last-three-epoch mixture, and the true retain-only model, with three-run means and standard deviations and wall-clock training time each way. Control quality: mean FQ, MU and PrivLeak* of the selected checkpoints across trajectory grids, against the final step, against base-reference selection under the same rule, and against oracle selection with the true retain-only model — the oracle is the ceiling that says how much of the possible gain a proxy actually captures. Distillation: FQ and MU of the final checkpoint and of the RGES-selected checkpoint, for a proxy teacher and a true retain-only teacher.

## What they found

On reference construction, the default last-three-epoch mixture reaches FQ of 94.70 ± 7.06 on Llama-3.1 and 96.47 for the three-seed control, against 99.19 ± 0.70 for the true retain-only model, while beating single LoRA members (83.04 ± 18.69) and cutting variance; it costs about one third of the three-seed cumulative training time, which the authors put at 17.5 and 14.4 percent of local full-parameter retraining. On MUSE the last-three mixture reaches PrivLeak* of 19.64 ± 0.47, better than single members at 25.41 ± 2.65 and the three-seed mixture at 21.36, at 48.5 percent of full retraining time.

The motivating experiments are the part worth carrying. Under a retain-only model on TOFU Forget05, 43.57 percent of correct answer tokens in the first three positions of a sensitive span rank first and 70.30 percent rank in the top ten; restricting to span-initial tokens gives 27.75 and 56.84 percent. So a high probability on the correct token is not evidence of insufficient unlearning, because the reference has it too. Along a PALU trajectory, the checkpoint closest to the reference is the middle one (both one-sided gaps around 0.055 and 0.060 at step 25); by step 60 the weaker-preference term has grown to 0.245 while MU rises from 61.04 to 63.65 — utility improving as the model drifts away from the target behaviour. A contrast trajectory with utility collapse shows MU at zero from step 12 and one repeated answer for all 617 utility questions. The two forms of over-unlearning are told apart by tracking the gap and by looking at utility, not by looking at the final score alone.

For control, proxy-reference selection beats both the base reference and the final step in every evaluated group; mean FQ reaches 35.14 on Llama-2 and 22.43 on Llama-3.1, within 2.75 and 5.52 points of the oracle, and mean PrivLeak* on MUSE is 79.12 against an oracle of 78.56. Distillation with a proxy teacher is much weaker than with the true retain-only teacher (39.35 or 46.63 before selection against 79.34), but RGES replay over the distilled trajectory lifts FQ to 71.26, close to the teacher's ceiling — the selection layer recovers most of what the weak teacher costs. Utility moves in opposite directions across the two teacher mixtures when selection is applied, which the authors report rather than explain.

## Limits and open problems they name

The paper is presented as preliminary in several places. The proxy approximates forget-set behaviour but not capability: deployed directly it trails the retain-only model by 31.85 and 51.20 ROUGE-L points on Real Authors and makes author-entity errors, which is why the authors insist it calibrate unlearning rather than replace the retain-only deployment. The MUSE main results lean on officially released Llama-2 models because Llama-3.1's pretraining cutoff postdates the MUSE corpus. RGES is bounded by the trajectory it watches, and the two-sided gap needs a per-question score distribution that MUSE does not have, so MUSE uses a ranking statistic instead. The proxy assumption itself — that a low-rank update carries the behaviourally relevant part of retain-set learning — is a hypothesis, tested only by how well the resulting reference scores.

## What we take from it

Three things.

First, **the reference is the prediction, and it must be scored against its own ceiling.** The paper's whole design rests on a cheap model that forecasts what a distant, expensive model would output; it is priced on three axes at once — closeness to the true reference (FQ, PrivLeak*), cost in wall-clock relative to the true procedure, and how much of the oracle gain the cheap reference converts into selected-checkpoint quality. For us: any surrogate or proxy we use to stand in for an intervention we cannot afford is reported with its distance to the true object, its cost ratio, and the fraction of the achievable gain (oracle ceiling) it actually delivers — a cheap proxy that is close in distribution but converts to little gain is not working, and the three numbers separate those cases.

Second, **a one-sided decomposition of a symmetric distance turns "stuck" and "overshot" into distinguishable outcomes, and the two-sided p-value hides the difference.** This is the same move the folder already carries for signs, and it generalises: any distance we compute between a model's behaviour and a target should be split by side, because the two sides mean opposite things and need opposite corrections.

Third, a warning with teeth: **the reference can already prefer the thing you are unlearning, so "the correct answer still scores high" is not evidence the edit failed.** 43.57 percent of correct tokens rank first under the retain-only model. Any evaluation of ours that scores an intervention by "the target score went down" is measuring the wrong quantity unless it first measures what the target-score distribution is without the intervention.

## Tags

unit: whole-model
form: replacement-model
method: training-interpretable
eval: benchmark
goal: control/editing
