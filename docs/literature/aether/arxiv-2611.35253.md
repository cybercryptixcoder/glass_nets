# Understanding Sparse Autoencoder Dictionary Size for Unlearning and Mechanistic Interpretability in LLMs

- **Key:** arxiv-2611.35253
- **Authors / organisation:** Amartya Hatua (Fidelity Investments), Filip Cano (Institute of Science and Technology Austria), Badri Narayan Subudhi
- **Date:** 2026-11-25
- **Link:** https://arxiv.org/abs/2611.35253
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Two design choices in SAE work are usually treated as either irrelevant or as things to be tuned per application: how wide the dictionary is, and which layer the dictionary is fit on. The authors argue both choices can silently decide whether an SAE "explanation" is even about the concept at hand - an SAE at a layer the concept does not pass through gives a misleading reading, and a dictionary too narrow will merge unrelated things into the same unit while an enormous one may spend capacity on units nobody uses. They ask whether the two choices change what an SAE-guided intervention can achieve, and whether any change can be explained by how well the dictionary separates the behaviour to remove from the behaviour to keep. The larger goal is to move SAE-based editing from trial and error toward a stated dependence on model scale and on a measurable property of the dictionary (feature separation).

## What they studied

Four open models across a scale ladder: GPT-2 Small (117M, 12 layers, width 768), GPT-2 Medium (345M, 24, 1024), GPT-2 Large (774M, 36, 1280) and Llama-3.2-1B (1B, 16 layers, width 2048). Every model is first LoRA-fine-tuned on TOFU, synthetic author profiles with question-answer pairs, and one author is chosen as the forget target with 19 forget authors used in the overlap analysis. The unit of analysis is a **feature id in a residual-stream ReLU SAE**: one SAE is trained per (model, layer, dictionary size) with D in {4K, 8K, 16K, 32K, 64K}, giving expansion factors D/d from 2.0x (Llama at 4K) to 85.3x (GPT-2 Small at 64K). Nothing here is a circuit or a direction; the objects are individual dictionary entries, ranked, selected and damped.

## How they did it

1. Fine-tune each model on TOFU with LoRA (rank 32 and alpha 64 for the GPT-2 family, 16/16 for Llama, cosine schedule, 512-token sequences, listed in full in the appendix).
2. Train a ReLU SAE on the residual stream at every layer of every model at every one of the five dictionary sizes, with reconstruction loss plus an L1 penalty whose coefficient is set per size (scaled as 1/D for the GPT-2 arms, fixed at 1e-3 for Llama). Architecture and sparsity protocol are held fixed so that the sweep is the only moving part.
3. Run a null-test quality-control check on every configuration, passing it only when an ICC statistic falls below 0.05; 424 of 438 configurations pass (Llama is the weak arm at 70 of 80).
4. For each forget author, compute the mean SAE activation over the forget set and over the retain set per feature, and take the difference as a contrast score.
5. Select the top K features by contrast (K in {50, 100, 200, 500}) and, at inference, multiply each selected feature's activation by a weight that decays exponentially in its normalised contrast (alpha = 4), leaving unselected features untouched. The decoder carries the edited latent back into the residual stream.
6. Score unlearning as a selectivity ratio: the rise in language-model loss on the forget set divided by the rise on the retain set, with a 1e-5 stabiliser; values above one mean the intervention hurt forgetting more than retention.
7. Separately, measure how much the forget and retain sets share features: Jaccard overlap of the thresholded active sets, computed over the top 2,048 features by contrast and, as a robustness arm, over all alive features.

## What counts as an explanation here

A **feature dictionary plus a ranked intervention set**. Understanding means: here are the units the model uses for this author, here is how much of the forget-versus-retain difference they carry, and here is what happens to the model's losses when those units are scaled down. It is explicitly partial - the paper does not claim the top-K set is the mechanism, only that suppressing it is a selective handle - and it makes no prediction beyond the intervention it runs. The one piece of structure in the explanation is the overlap number, which the authors offer as the reason a wider dictionary helps: selectivity is read as a consequence of the dictionary separating forget activity from retain activity.

## How they judged success

The primary metric is the selectivity ratio of loss increases on forget and retain splits, averaged over layers and reported with 95 percent confidence intervals (Table 3), with the four models collapsed into four columns. Trend is read against expansion factor rather than raw size, and the layer axis is drawn as median selectivity by normalised depth. The explanatory axis is Jaccard overlap (Table 4) computed two ways (top 2,048 by contrast; all alive features) with an activity filter that drops features whose forget-plus-retain mean is below 1e-6. Controls and diagnostics: the 96.8 percent null-test pass rate, an appendix table that disambiguates the ratio into its two raw deltas (Table 5), and a LoRA configuration held identical across the GPT-2 arms.

## What they found

The dictionary-size effect is **model-dependent, and it mostly lives in the larger models**. GPT-2 Small is flat to slightly negative across the sweep (2.34 at 4K down to 2.03 at 64K); GPT-2 Medium rises modestly (2.55 to 3.48, with the widest cell carrying a 0.86 interval); GPT-2 Large jumps from 1.08 to 5.52, with the real step between 8K (1.10) and 16K (4.32); Llama rises steadily from 3.08 to 6.06. Read against expansion factor the same ordering holds, and the authors note the pattern survives normalising by layer width - so it is not simply "bigger dictionaries for bigger hidden dimensions".

Feature separation moves in the same direction as selectivity in two of the four models. The top-2,048 overlap falls from 0.972 to 0.455 in GPT-2 Medium and from 0.899 to 0.468 in GPT-2 Large, and in Llama it falls overall (0.909 to 0.739) but not monotonically. Over all alive features the same downward pattern appears for the three larger models (Llama 0.944 to 0.331, GPT-2 Medium 0.902 to 0.805, GPT-2 Large 0.902 to 0.801) while GPT-2 Small stays at 0.96-0.97, i.e. the narrow model's dictionary never separates the two sets at all. Layer choice produces wide variation with no shared trend: the paper states outright that there is no a priori way to pick a layer.

The ratio is doing a lot of hiding, and the appendix says so. In GPT-2 Small the forget delta itself collapses across the sweep (94.3 to 18.3) while the retain delta falls in step (42.1 to 10.3), so the ratio's small decline conceals a large weakening of the intervention altogether; in Llama the retention cost doubles between 4K and 64K (3.0 to 23.8) even as the ratio climbs.

## Limits and open problems they name

- **The unlearning is not persistent.** Features are suppressed only while the SAE sits in the forward pass; no weights are rewritten, and the authors state plainly that committing the edit back into the model is out of scope.
- **Not certified deletion.** The ethics section warns that benchmark loss changes do not rule out recovery by adversarial prompting, and that shared features can damage retained knowledge.
- **TOFU's cleanliness is the reason it was chosen, and is also the limit.** Synthetic authors absent from pretraining remove entanglement with real knowledge, but real requests have fuzzy boundaries, paraphrases and overlaps.
- **One benchmark, four models, one SAE family** - ReLU, deliberately, so that dictionary size is the only variable - which the authors list as a coverage limitation.
- **No adaptive selection rule.** The conclusion names finding the best size and layer per model and task as future work, which means the paper's own practical advice is still "sweep and measure".

## What we take from it

- **Method:** the contrast-score-plus-normed-suppression recipe is a cheap, well-specified way to turn a dictionary into a per-concept intervention set, and the exponential weight in the normalised contrast is a better default than uniform ablation of a top-K list.
- **Measure (the one to reuse):** report a ratio metric together with its two raw deltas. The appendix table shows one scalar reading as "slightly worse" (GPT-2 Small) when the underlying intervention had weakened several-fold, and as "better" (Llama) while the collateral cost doubled.
- **Framing:** an SAE's usefulness for editing is a claim about **separation inside the dictionary**, not about dictionary size in the abstract - which gives us a measurable precondition to check before believing any dictionary-based account: does the concept's active set actually come apart from the rest, and does that separation move with the behaviour we care about?
- **Warning:** the layer axis is a hyperparameter with no general rule, so any explanation we locate at a layer is a choice we made and should test against neighbouring layers rather than assume.
- **Warning:** a four-model ladder of three GPT-2 sizes plus one Llama is a scale correlation, not a controlled scale test - architecture, training data and tokeniser move with parameter count.

## Tags

unit: feature
form: dictionary
method: SAE
eval: downstream-task
goal: control/editing
