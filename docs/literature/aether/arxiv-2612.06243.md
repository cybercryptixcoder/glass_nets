# Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs

- **Key:** arxiv-2612.06243
- **Authors / organisation:** Mohit Singh Chauhan, Dylan Bouchard; no affiliation line printed on the abs page
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.06243
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Detecting a model's own hallucination usually means reading a confidence score derived from the model's token distribution or from agreement among several samples. Regulators now push providers to mark machine-written text, and the commercial providers already use text watermarks by default. A watermark is a change to how the next token is chosen, keyed on a secret and on the tokens that came before, so it changes exactly the quantities those scorers read. The authors ask whether watermarking therefore breaks confidence scoring, under which deployment conditions, and how a user who can only see the API's text and top-K probabilities can get the scorer back. The wider aim is a statement of *when* the damage happens and is predictable: the paper separates the cases where a guarantee proves that the scorer is untouched from the cases where the scorer silently degrades and one has to be told what to look at.

## What they studied

Five open-weight chat models (Qwen3-8B, Gemma-4-12B, Llama-3.1-8B, Phi-4, Nemotron-Nano-9B) and two commercial APIs whose watermark can be switched off (GPT-6-luna, Grok-4.20). Four watermark schemes — a green-list logit lift, a vocabulary-order split with mass doubled at one end, a knockout tournament over candidate tokens, and a Gumbel-noise sampling scheme at temperature. Four short-form data sets (three question-answering sets and a math set, one thousand questions each) plus a long-form biography extension. The unit of analysis is not any internal object: it is one **confidence score** attached to one response, its AUROC against the correctness label, and the **joint distribution of that score with correctness** as a function of the sampling design.

## How they did it

Each model writes one original response per question at temperature one, without a watermark and under each scheme. For every original they draw three families of five reference samples: under the original's key (a *fixed* key, the configuration providers have reason to reuse), under a fresh key for each sample, and under the fixed key but with each sample instructed to echo a distinct random salt before answering, which is then stripped before scoring. Scorers are grouped by what they can see: white-box ones over token probabilities, agreement ones over the samples, and self-assessment ones where the model judges its own answer. The paper splits access into *full* (key plus unwatermarked probabilities) and *API* (text plus top-K watermarked probabilities only), then measures the change in AUROC per model, data set and scheme, each scored as a difference from that scorer's own no-watermark run with the same drawing rule, with bootstrap intervals. Two proofs accompany the experiments: one says that for watermarks that leave the distribution unchanged on average over keys, scorers computed from unwatermarked probabilities or from new-key samples have the same joint law with correctness as with no watermark at all — with the exception that a response repeating an earlier token window can be perturbed — and that under the deterministic Gumbel variant both score families collapse to constant maximum confidence; the second says that echoed salts give the first answer tokens independent seeds up to a collision event that they then measure. Ablations vary what the salt is, how long it is, and how strong the watermark is; a grader is validated against two human annotators.

## What counts as an explanation here

A **factorial diagnosis plus a repair**: a decomposition of the AUROC loss into two named channels — scorers reading watermarked probabilities, and reference samples sharing one key — each with a condition under which it vanishes (unchanged-average watermarks, new keys), so the loss is attributable to the deployment choice that caused it rather than to the watermark in general. The repair is a **black-box generation protocol**, not a description of anything inside the model. It is partial and says so: it restores agreement scorers only, works only if the model obeys an instruction, and on long-form text recovers only part of the loss.

## How they judged success

AUROC of each scorer per data set, model, scheme and sampling condition, with the change against the same scorer and procedure without a watermark, and bootstrap intervals on those changes (every scorer, tables in the appendix). Supporting measures that rule out a cheaper explanation: the change in plain answer accuracy under the watermark (so the base rate is not driving the AUROC move), the share of reference samples identical to the original, and the mean cosine agreement of samples with the original — the two quantities that are supposed to explain the agreement-scorer losses. A prediction-rejection-ratio re-analysis. Controls include a salt placed only in the prompt but not echoed, a single salt shared by all samples, fresh keys (the full-access remedy) as an upper bound, a one-to-sixteen-token salt-length sweep, and watermark-strength sweeps.

## What they found

With full access the scorers barely moved: single-generation scores built from unwatermarked probabilities lost at most a few thousandths of AUROC, new-key agreement scores at most five thousandths, and a self-assessment score at most one hundredth. With API access the effect depended on the scheme's aggression. The two gentle schemes (green-list lift, order split) cost at most about one hundredth. The tournament watermark and the Gumbel variant cost roughly five to nine hundredths for single-generation scorers and roughly ten to fifteen hundredths for agreement scorers, and the same schemes were the ones under which fixed-key samples most often reproduced the original — the share of identical samples rising from about a fifth to a half without a watermark to two thirds or more under the tournament scheme, and to nearly one under deterministic Gumbel, where agreement scorers sat at chance. Echoed salts brought agreement scorers back to within about one hundredth of unwatermarked sampling under every scheme, and to within about one hundredth of fresh keys on the same originals; the paper's cleanest cell is one question-answering set under the tournament scheme, where agreement entropy over models went from high eighties without a watermark to mid sixties with the fixed key and back to high eighties with salts. The ablation table is the informative one: a salt only in the prompt barely helps, a salt echoed but shared by all samples recovers about half the gap, and only a distinct echoed salt reaches the fresh-key level — the paper reads this as its proof condition being exactly what is needed. A single-token salt already works; longer salts matter only for schemes that take a minimum over hashes. On the two commercial APIs the watermark lowered agreement scorers by roughly two to four hundredths, all with intervals excluding zero on one API, and salts recovered the loss; on one API salting also improved the scorer without any watermark present, which the authors report but do not explain.

## Limits and open problems they name

Salting needs the model to follow an instruction: four of five open models echoed the salt in essentially every sample, but one echoed it in as few as four fifths on one data set, which weakens the effective sample count. The salted samples are drawn from a distribution conditioned on the salt, and without a watermark this shifted AUROC by up to a noticeable fraction for individual model-task cells, so the instruction is not neutral everywhere. Everything runs at temperature one; lower temperatures shrink the entropy the watermark exploits. Salts were applied only to agreement scorers, so the self-assessment scorer's loss when computed from watermarked probabilities remains unfixed for API users. On long-form text only part of the key-reuse loss returns, since salting only reseeds the first few positions of an answer and later positions of two long samples can still collide. The two commercial experiments cover two providers, neither of which documents its key policy, and the regulation that forces the watermark specifies neither key reuse nor whether watermarked probabilities are exposed, so the authors' advice is aimed at choices nobody is currently required to make well.

## What we take from it

A **method and a warning for our label sources.** Any judge, self-consistency check or re-score that we run through a commercial API is computed from text that a provider may have altered, and the alteration can inflate agreement for reasons that have nothing to do with correctness. The diagnostic is cheap and mechanical: report the share of repeated outputs among our samples beside the confidence statistic, because agreement statistically engineered into the sampler looks exactly like agreement caused by certainty.

A **measure**: the "share of reference samples identical to the original" as the single observable that predicts how much an agreement-based statistic can be trusted — it rose in step with the loss in every scheme, and the deterministic limit put agreement scores at chance. We have been reporting agreement numbers without it.

A **design rule** for any multi-sample read-out we build: the samples have to be drawn from distributions that are *independent conditional on the prompt*, and the paper shows this fails silently whenever a hidden shared key or hidden state (a cached sampler seed, a fixed decoding config, a per-session random number generator) conditions all draws on the same values. Checking that the draws are distinguishable before they agree is one table row of work.

And a **framing** worth keeping: the guarantee here is stated per *coordinate of the read-out* — the same watermark leaves one scorer's joint law with correctness provably unchanged and another's badly damaged — which is the form any claim of ours should take when we say an instrumentation does not disturb what it measures.

## Tags

unit: whole-model
form: probe
method: probing | other
eval: benchmark | downstream-task
goal: evaluation-of-methods | safety/auditing
