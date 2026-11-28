# Automated Attention Pattern Discovery at Scale in Large Language Models

- **Key:** arxiv-2604.03764
- **Authors / organisation:** Jonathan Katzy, Razvan-Mihai Popescu, Erik Mekkes, Arie van Deursen, Maliheh Izadi; Delft University of Technology
- **Date:** 2026-04-04
- **Link:** https://arxiv.org/abs/2604.03764
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Circuit discovery produces precise explanations of narrow, hand-crafted behaviours, and the authors argue those explanations neither travel to other settings nor fit the budget of a study at real scale. Their alternative is to stop explaining any single behaviour and instead mine *recurring* attention patterns across a large corpus, treating the pattern inventory itself as the useful signal. They want a cheap global map of which components support correct behaviour and which obstruct it, so expensive fine-grained methods can later be aimed at the few heads that matter. The larger goal is an interpretability pipeline whose cost stays flat as models and data grow, and whose inputs are ordinary noisy data rather than curated prompts.

## What they studied
Models: StarCoder2 at 3B, 7B and 15B parameters. Data: Java files from The Heap, a code dataset deduplicated against StarCoder2's training corpus, with completion scenarios mined by abstract syntax tree rules; contexts truncated to exactly 256 tokens, with 3–10 token spans masked and sentinel tokens inserted. Unit of analysis: a single attention head's 256×256 attention matrix - a two-dimensional object rather than the one-dimensional feature most interpretability tooling assumes - summarised as a discrete cluster identity per head per inference. Eleven tasks were mined, ten of them code-completion families (identifiers, boolean/string/numeric literals, boolean/arithmetic/assignment operators, closing brackets, end of line) plus a noise-input control.

## How they did it
Attention patterns from correct generations only were log-scaled and fed as one-channel images into a ViT-based masked autoencoder (AP-MAE; 101M encoder, 25M decoder, patch size 32, mask ratio 0.5), trained on 72M patterns in under 100 GPU-hours. The paper notes correct-only filtering was a convergence precaution, since outliers broke training. The trained encoder was cross-evaluated on patterns from each of the other two target models to test transfer. For pattern mining, 10,000 samples per task per model were encoded via the [CLS] token, then reduced to 8 dimensions with UMAP and clustered with HDBSCAN *per head*, giving up to 1,920 independent clustering pipelines per model. Clusters were inspected qualitatively against known head types. For classification, each head's cluster assignment became a categorical feature (720 to 1,920 features) and a CatBoost gradient-boosted tree was trained per task to predict whether the generation was correct, with SHAP values used to rank heads. For intervention, heads at the extremes and near zero of the SHAP distribution, plus random-head controls, were zeroed out in increasing numbers (1 up to 800) and 1,000 originally-correct and 1,000 originally-incorrect generations were re-run per condition.

## What counts as an explanation here
A pattern dictionary plus a sparse ranking of heads. The pattern side is descriptive: a set of recurring 2-D motifs (induction-like diagonals, vertical stripes, and what the authors describe as previously undocumented square-band structures) recovered without hand-written rules. The head side is a selection apparatus: the explanation of *behaviour* is a per-head importance score from an offline classifier, not a mechanism. The authors are explicit that the method identifies patterns without yielding explicit explanations, and is meant as a front end that directs finer-grained circuit work. It is partial by design and predicts something concrete - correctness, without labels - rather than predicting the mechanism.

## How they judged success
Four measures: reconstruction loss of masked attention patterns, cross-model loss transfer (each AP-MAE on the two models it never saw), classifier accuracy with 95% confidence intervals over 10-fold cross-validation on a 90/10 split, and net change in correct generations from head-zeroing against random-head and near-zero-SHAP controls. Qualitative cluster inspection stands in for a pattern-quality metric; the noise-input task is the control for "would these patterns form anyway".

## What they found
Cross-model reconstruction held up: losses of 7.07, 7.78 and 9.53 (×10⁻³) for the 3B-trained model on the three target models, 7.55, 7.17 and 9.29 for the 7B-trained one, 9.57, 10.05 and 7.59 for the 15B-trained one, with the authors reporting the off-diagonal values typically within one standard deviation of same-model performance. Correctness classification ran 55–70% depending on task; identifier, boolean literal and string literal tasks sat at 55–60%, near the random-masking baseline, while end-of-line prediction was best, just over 70% for the 15B model. The authors report no correlation between classification accuracy and the target model's own task accuracy. Zeroing the highest- and lowest-SHAP heads raised correct generations by up to 271 for end-of-line at 15B and 112 for string literals at 3B, but continuing past a task-dependent head count caused collapse to zero correct generations rather than a gradual decline - at 3B, after 200 positive and 100 negative SHAP heads on string literals and after 400 positive and 200 negative heads on end-of-line, with roughly 200 heads at 7B for string literals and 400 for end-of-line.

## Limits and open problems they name
Attention patterns were trained on correct generations only, so the "incorrect patterns are anomalous" hypothesis is stated as untested. Fixed 256-token contexts exclude sequence-length effects. The work is Java-only, and extending it to natural language would require probabilistic parsers whose failure modes are unknown here. Tasks were chosen from prior literature with no formal definition of what counts as a task, which the authors name as a field-level gap. The MAE is expensive and only sees whole images, so it cannot decompose a pattern into motifs at several scales - the two similar square structures landed in different clusters - which motivates cheaper CNN or bag-of-visual-words successors. Most importantly, the paper states plainly that it locates regions of interest without revealing mechanism, and its account of the intervention (competing circuits losing a resource race) is offered as a speculation needing more work.

## What we take from it
A methodology warning and a control we should adopt. The warning: a head ranking that comes from an offline classifier over cluster identities is a *correlational* readout at a coarse grain, and when it is used to choose what to intervene on, the intervention result is not independent evidence about the ranking. The useful part: the noise-input task is a cheap discriminant for "does this structure depend on the input", and the random-head control with matched cardinality is what makes the collapse interpretable. Also worth borrowing: reporting a per-head cluster *count* as a diversity/specialisation statistic, and scoring a discovery tool's usefulness by classifier accuracy rather than by reconstruction loss alone.

## Tags
unit: head
form: dictionary
method: weight-analysis, other
eval: downstream-task, human-rating
goal: understanding, evaluation-of-methods
