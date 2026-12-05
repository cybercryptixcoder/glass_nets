# HypOC: Hypothetical Output Conditioned Prompting for Ranking-Based Classification

- **Key:** arxiv-2612.05954
- **Authors / organisation:** Benoît Ronval, Pierre Dupont, Siegfried Nijssen; ICTEAM, UCLouvain (Louvain-la-Neuve) and DTAI, KU Leuven
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05954
- **Kind:** paper
- **Read from:** full text (v1 HTML; abstract, S1-S6 including Tables 1-4 and Figures 2-5 as captions and prose, reference list as entries; no plotted value read)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
They target a task they call ranking-based classification: pick a very small number of items out of a large pool (paper acceptances, hiring shortlists, awards), where positives are rare, the labels are group decisions that are noisy near the cutoff, and results are usually not published. LLM judges are the obvious tool and the authors argue they fail in three ways in this setting: no interpretable reason for a rejection, a positivity bias they call sycophancy that is fatal when the acceptance rate is tiny, and vulnerability to text planted in the input to push toward acceptance. The goal is a pipeline that keeps an LLM in the loop but hands the final decision to something a human can read and audit.

## What they studied
No network internals are examined. The unit of analysis is a set of texts plus a hand-written list of named features, and the output is a ranking and a positive/negative label per text. They work on three conference corpora (ICLR 2024, ICLR 2025, NeurIPS 2025) pulled from the OpenReview API — a filtered "strong" subset where reviewer means sit clearly above or below conference thresholds, and an unfiltered full set, each around a thousand papers apart from the NeurIPS strong set, which is smaller because fewer rejected papers are released — plus two ordinary sentiment benchmarks (Rotten Tomatoes, Yelp). The scoring LLM is mainly an eight-billion-parameter Llama 3.1 at temperature 0.7, with Phi-4 and Qwen 3 run as replication.

## How they did it
Each text is scored by the LLM on thirteen named features (novelty, soundness, presentation, contribution, impact and the like), each given an integer from one to nine, with a short rationale generated before the scores as reasoning tokens. The method asks for the same scoring twice, from two separate calls that differ only in a hypothetical label appended to the prompt: one call assumes the text is accepted, the other assumes it is rejected, regardless of the truth. The two score vectors are concatenated into one row, a logistic regression is fitted on the training rows, and the fitted probabilities rank the held-out texts. The number to label positive follows the training prior. A second selection mode abstains: classify the top and bottom slices of the ranking, leave the middle unlabelled. Baselines are a naive version of the same two-stage pipeline without the hypothesis labels, a judge that re-reads the naive scores and rewrites them, a plain LLM classifier that decides directly, and always-reject. A prompt-injection arm prepends a sentence asserting the paper is excellent to every input; a separate sweep varies the abstention fraction. Evaluation is three-fold cross-validation with balanced accuracy, precision, recall, F1, Spearman correlation against the reviewers' mean rating, and AUC against the decision.

## What counts as an explanation here
A feature list plus a fitted linear model, plus a visualisation of each feature's contribution to the final probability. It is an explanation of the decision path — which named aspect pushed an item up or down — and explicitly not an account of the scoring model's internal computation. The authors call it interpretable in the human-audit sense: a reviewer can read the contribution grid and see why a paper sat where it did. It predicts nothing about an unseen input beyond the ranking itself.

## How they judged success
Balanced accuracy, precision, recall and F1 under both the all-classified and the abstaining regime, Spearman correlation between the model ranking and the human-reviewer rating, and AUC against the actual decision, averaged over three folds with standard deviations reported. Baselines are the four listed above; the sycophancy claim is supported by comparing the mean per-feature score distribution under accept-hypothesis, reject-hypothesis and no-hypothesis scoring, and the injection claim by the drop from the clean table to the injected one.

## What they found
The hypothesis-conditioned pipeline leads on the strongly-labelled ICLR sets across balanced accuracy, F1 and Spearman, with the abstaining regime adding a large F1 margin on top, and remains the best method on the NeurIPS set where every method is working with a much harder positive base rate. Ablating to a single hypothesis costs several points of balanced accuracy on both ICLR years, so the second call is not decoration — it is what both suppresses the optimistic shift and improves ranking. The naive pipeline without hypotheses lands close to the full method on the strong sets but collapses under injection, whereas the conditioned version loses less; the authors attribute the gap to the hypothesis sitting at the end of the prompt, where planted text earlier in the document has less purchase. The scoring plots make the sycophancy claim concrete: without a hypothesis the LLM returns scores that are as high as or higher than the accept arm, and even accepted-versus-rejected papers differ only slightly per feature, which is why they rank rather than threshold. Plain LLM classification shows near-perfect recall with near-chance precision, which is the signature of always answering "accept". On the two ordinary benchmarks the method is at or near the naive baseline rather than clearly ahead, and with abstention both reach close to perfect on the easy subsets.

## Limits and open problems they name
The labelled data are proxy labels, since conferences do not publish a pure ranking and the authors derive one from reviewer means; the labels are admitted to be ambiguous near the cutoff. The task is hard for humans and LLMs alike, which is why they rely on relative ordering rather than absolute calibration. The features are hand-written rather than learned, chosen for control over redundancy and label leakage, which limits transfer to domains without a known vocabulary of aspects. Performance on the full unfiltered sets is materially lower throughout. The same LLM scores both hypotheses, so a shared bias that is not label-directional would survive both arms. The injection arm is a single fixed sentence, not an adversarial search.

## What we take from it
A method and a warning. The method: if an LLM readout must feed a decision, ask for it twice under opposite hypothetical verdicts and keep both vectors rather than one, then hand the pair to a model whose weights are readable — this converts an opaque judge into a linear combination of named aspects and is the cheapest available counter to a readout that is shifted in one direction. The warning is more useful for us: a readout can be biased toward the affirmative and look accurate, because on an imbalanced task the biased answer is the base rate, and recall looks excellent while precision is chance. Any probe or judge we trust on an imbalanced decision needs precision beside recall and a distribution check under a deliberately inverted prompt.

## Tags
unit: whole-model
form: description
method: probing
eval: downstream-task, benchmark
goal: evaluation-of-methods, safety/auditing
