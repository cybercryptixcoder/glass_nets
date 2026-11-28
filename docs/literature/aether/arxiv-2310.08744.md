# Circuit Component Reuse Across Tasks in Transformer Language Models

- **Key:** arxiv-2310.08744
- **Authors / organisation:** Jack Merullo (Brown University); Carsten Eickhoff (University of Tübingen, School of Medicine); Ellie Pavlick (Brown University)
- **Date:** 2023-10-12 (v1); v3 2024-05-06, the version read
- **Link:** https://arxiv.org/abs/2310.08744
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

The standing complaint about circuit work is that every circuit is a story about one task: find one for IOI, one for arithmetic, one for retrieval, and you have a pile of case studies, not an understanding of the model. The authors take that complaint literally. They look at a circuit discovered on a small model and a toy task — Wang et al.'s IOI circuit in GPT-2 small — and ask whether an analysis built on one task can be carried over to a different task in a bigger version of the model. Their target is the strongest possible version of the reuse hypothesis: not just that single detectors like induction heads recur, but that a whole multi-step subcircuit, with its internal inhibition apparatus, is repurposed to do a typologically similar job on inputs that share no surface structure. The larger goal is a predictive account: if the model solves new tasks by wiring a handful of general algorithmic blocks together, then a circuit read off one task should let you say in advance how the model will behave — and fail — on another.

## What they studied

Models: GPT-2 small (the original circuits were found there), GPT-2 medium as the main testbed for both tasks, and a preliminary head-level sweep of GPT-2 large and GPT-2 XL. Unit of analysis: attention heads, both as graph nodes and as senders/receivers of patched activations at specific token positions; MLPs are left free to recompute rather than patched. Two tasks: IOI (1,000 examples, the model prefers the IO name over the subject 100 percent of the time) and a simplified Colored Objects task built from BIG-Bench (1,000 examples, 17 object nouns, eight colours, always tokenised to equal length, with 1,000 counterfactual variants for patching). GPT-2 medium only reaches 49.6 percent on Colored Objects, and quite deliberately the paper is as interested in that failure as in the reuse.

## How they did it

Path patching in three backwards passes per task: patch each head into the logits at the end position to find movers, patch head queries to find what biases the movers' attention, then patch into those senders to find what feeds them. The IOI circuit from Wang et al. is reproduced on medium first, and the reproduction is not cosmetic — the negative mover 19.1 behaves differently from its small-model counterpart, attending only to the second subject rather than to all names, and it turns out to be the single most important head for the logit difference. The same three passes are then run on Colored Objects and the two circuits are overlaid, thresholded at the top 2 percent of heads per pass. The overlap is quantified as shared in-circuit heads, and the appendix adds Greater Than and World Capitals as reference points — one expected to overlap little, one expected to share the copying step — to show that high overlap is not free for any pair of circuits. Finally they intervene: in the forward pass they force the three inhibition heads to attend from the end position to the two wrong colour options and force the negative mover to demote them, then check not only accuracy but whether the untouched mover heads change their attention and logit attribution in the way the IOI circuit predicts.

## What counts as an explanation here

A causal circuit: a named set of heads, a three-stage algorithm (detect a duplication → bias where the mover heads look, negatively in IOI and positively here → copy from the attended token), and a directed graph of patched paths. It is partial by construction — attention heads only, MLPs recomputed, the input distribution synthetic. What makes it more than a description is the claim to predictability in two directions: across tasks (the same heads do the same jobs on different inputs) and downstream (forcing the input to one stage should change the next stage in a specific direction). The paper's own framing is that the *function* is the invariant and the exact head identity is not — a subtlety that the appendix's larger models make unavoidable.

## How they judged success

Four things: circuit overlap between the two tasks; whether the IOI circuit reproduces on a bigger model; accuracy change on Colored Objects under the forced-attention intervention, split by which intervention was applied (both heads, negative mover only, inhibition heads only); and, as the control that does the real work, whether the intervention's *downstream* effects match the IOI circuit's predictions — mover attention to the wrong colours falling while attention to the right one holds, mover logit attribution rising, and a rank correlation between each head's original path-patching effect and its change in contribution. A random-head control is run for the content-gatherer blocking experiment (three seeds, random heads from the same layers).

## What they found

At the 2 percent threshold, 25 of 32 in-circuit heads are shared, about 78 percent; the swap is three inhibition heads and the negative mover out, three content gatherers in. The same exact mover and induction heads do the copying in both tasks, though with different relative importance (18.5 dominates in IOI, 15.14 in Colored Objects, at 28 percent of the logit difference). The missing IOI apparatus is not absent from Colored Objects — it is *running on the wrong signal*: the inhibition heads do attend to plausible places, including the test colour words, but they spread attention across all of them instead of biasing against the wrong ones, because there is no duplication to tell them which tokens to suppress. Forcing them to attend from the end position to the two wrong colours raises accuracy to 93.7 percent with both interventions, 81.5 with inhibition heads alone, 78.1 with the negative mover alone, and introduces no new errors; blocking the content gatherers' view of the question object instead drops accuracy to 35 percent, about chance over three colours, against 49.9 for random heads from the same layers. The downstream check holds: mover attention to wrong colours falls 8.7 percent on average while attention to the right colour rises 2.7 percent, mover logit attribution roughly triples, and the Spearman correlation between a head's original path-patching importance and its post-intervention gain is 0.69 (p < 0.01). The reference tasks behave as the overlap claim needs: Greater Than shares 4 of 18 components with Colored Objects, 3 of 18 with IOI, mostly through induction patterns; World Capitals shares 4 of 7 mover heads but only 4 of 16 full-circuit components. And the cautionary appendix: at GPT-2 large, five of the top ten heads coincide between the tasks; at GPT-2 XL, none do — though in both, most of the important heads on either task are movers.

## Limits and open problems they name

No semi-automated or exact definition of circuit membership, so the 78 percent is explicitly a best effort on a threshold (Appendix I.3 states they do not solve overlap quantification); everything except the large-model appendix is heads only with MLPs recomputed. The intervention is an oracle, not something the model does itself — the authors are candid that they cannot say what blocks the inhibition heads from getting the right signal, and offer a layer-ordering bottleneck and redundant inhibition heads at scale as speculation. Generality is the largest open item: two tasks plus two reference tasks in one model family, a preliminary look at two larger models, and no test that the mover circuit is used for a task nobody would call selection-from-a-list. The failure mode of the larger models — same function, different heads — is reported but not resolved.

## What we take from it

A **method** and a **measure**, and a **warning** that matters more than either. The method: three-pass path patching read as a stage decomposition, then validate the decomposition by forcing an input into one stage and predicting the next stage's response, not just the final accuracy — an accuracy jump alone would be consistent with an oracle patching in; the predicted redistribution of attention is the part that discriminates. The measure: overlap reported at a declared threshold, with reference tasks that calibrate what a high number means. The warning: this is the first entry in the folder where a reuse claim is checked on a *pretrained* model with an *input distribution* the circuit was not discovered on, and the result is that head identity is not the reusable thing — function is. At XL the top-10 head overlap vanishes while the mover/negative-mover roles persist, which means a white-box model indexed by head number will not transfer across scale even when the mechanism does. For us, that says the inventory our model publishes should be of *functional slots with roles* (a suppression signal, a copy operator, a duplicate detector) with head bindings as per-model annotations, and that any reuse claim should be printed beside the overlap at two thresholds and against at least one reference task, so a shared set is never mistaken for a shared mechanism.

## Tags

unit: head
form: graph
method: patching
eval: patching | prediction/simulation
goal: understanding
