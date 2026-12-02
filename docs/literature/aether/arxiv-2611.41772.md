# ConceptBasis: A Separable, Additive Coordinate System for Concept Directions

- **Key:** arxiv-2611.41772
- **Authors / organisation:** Xinyun Zhou (University of Wisconsin–Madison), Walter Gerych (Worcester Polytechnic Institute)
- **Date:** 2026-11-30
- **Link:** https://arxiv.org/abs/2611.41772
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
A direction that reads one concept out of an embedding can work perfectly well on its own and still be
useless as a *coordinate*: if two directions share components, editing along one moves the other, and
summing several directions counts the shared part more than once. The authors ask the question the
linear-representation literature usually skips — can a collection of individually useful directions be
made into a separable, additive basis? They separate two distinct barriers that are routinely conflated:
statistical confounding (a direction derived from group means leans toward any concept that co-occurs with
the target) and geometric overlap (a direction estimated *after* controlling for co-occurrence can still
point partly along its neighbours). The larger goal is an embedding whose coordinates are each a less
confounded measure of their name, so that composition and test-time intervention stop leaking. It is a
step toward making a representation natively readable rather than post-hoc explained.

## What they studied
A frozen SigLIP 2 Giant vision-language encoder (1,536-dimensional image and caption embeddings), with
lightweight two-layer MLP adapters on each modality projecting into a 256-dimensional shared space. Data is
THINGS: 1,298 object classes for training, 278 disjoint classes for development, 278 disjoint classes for
test, 18,211 training images. The unit of analysis is the **direction** — a fixed dictionary of K = 256
named visual concepts, each with one unit vector, deliberately set to the embedding dimension so an
exactly orthogonal set is in principle achievable.

## How they did it
Concept construction runs in three passes over a multimodal model (Gemma 4 26B A4B in NVFP4): it proposes
5-50 one-or-two-word affirmative visual properties per training image; synonyms are merged not by spelling
but by *usage*, embedding each phrase into the frozen text encoder and correlating its per-class mean
similarity profile across the 1,298 training classes (first principal component of the class-by-phrase
matrix removed first, then complete-linkage clustering cut at correlation 0.5, yielding 303 clusters); and
the 256 most prevalent clusters are kept, dropping any that still correlate above 0.75 with one already
kept. A second, exhaustive pass then labels **every concept on every image** with a yes/no answer at
temperature 0, judged on the named object only, in all splits — because the sparse open tags (8.2 per
image) would otherwise be read by the regression as absence. Directions are estimated by **joint ridge
regression of the embeddings on all 256 labels at once**, so each row is the embedding difference for one
concept given the others (α = 0.01). Training then alternates ordinary in-batch contrastive updates with one
full-dataset orthogonality step per epoch, whose gradient is backpropagated *through the closed-form ridge
solution* into both adapters. Four arms share architecture, data and seed set 0-4: contrastive only; group-mean
orthogonality (same penalty, directions replaced by mean differences); ConceptBasis (partial effects, penalty
strength 1024); and direct composition, which swaps the orthogonality loss for a sampled retrieval loss.
Evaluation re-estimates directions from the final adapters and measures three things separately: RMS overlap
between the unit directions, ten-attribute compositional Recall@5 on the 278 class-disjoint test
representatives, and bidirectional image-text Recall@5 over 3,982 test pairs.

## What counts as an explanation here
A **direction dictionary**: 256 named unit vectors plus a standardized projection coefficient per concept,
intended as a coordinate system rather than a set of independent probes. The claim is genuinely predictive in
a narrow sense — the coefficients are supposed to be additive, so that summing the correct attributes makes
the source image the top retrieval hit — and the authors are careful that it is partial: the estimate controls
only for concepts *in the dictionary*, so it is a conditional effect, not a causal one, and they say so in the
limitations.

## How they judged success
Three metrics, each reported for every arm with standard deviation over five matched seeds: (1) **RMS
off-diagonal overlap**, the root of the mean squared cosine between all distinct direction pairs — a direct
geometric cross-talk number with a natural floor of zero; (2) **ten-attribute compositional Recall@5** over
24 fixed-seed random concept orderings per held-out class representative, a gallery retrieval that rewards
additivity; (3) **bidirectional image-text Recall@5** as the capacity-preservation control. Two ablations do
the real work: re-estimating *partial-effect* directions from the contrastive-only adapter isolates the
estimator (Table 2), and whitening those directions post hoc to exact orthogonality isolates readout
cleanliness from embedding geometry. A named-coordinate readout (macro AUROC over 174 concepts shared with
SpLiCE's vocabulary) checks that the coordinates still mean what they are called, and SpLiCE is included as a
training-free external comparison on that axis only.

## What they found
ConceptBasis reaches RMS overlap .057 against .124 for group-mean orthogonality and .171 for contrastive-only,
with ten-attribute compositional Recall@5 .728 versus .620 and .572, while bidirectional retrieval is
essentially flat (.967 versus .968 and .968). The ablation is more informative than the headline: swapping
group means for partial effects on a contrastive adapter drops overlap .171 to .111 but leaves compositional
retrieval almost unchanged (.572 to .575), so the estimator alone buys geometric tidiness and no additivity.
Holding the estimator fixed, orthogonality training on group-mean directions slightly *hurts* (.518), while
ConceptBasis reaches .728 — the gain is in training the adapter against the partial effects, not in either
piece alone. Post-hoc whitening gives overlap 0 and only .657, roughly half the additivity gain, which is the
entry's sharpest result: perfectly orthogonal readout axes cannot cancel overlap that remains in the embeddings.
Two negative findings sit beside the positives. Direct composition, supervised on the retrieval task itself,
beats ConceptBasis on that task (.822) while leaving nearly twice the overlap (.104), so the two objectives are
not interchangeable. And group means win the named-coordinate readout (.907 versus .868), exactly because an
estimator allowed to use correlated concepts has more predictive signal — cheaper accuracy bought with crosstalk.
On SpLiCE the substitution failure is plain: at sparsity penalty .25 it fires 13.5 atoms per image while the
exact-name atom is zero for 92.7 percent of positive images, and 41 of the 174 shared concepts never activate
on any positive.

## Limits and open problems they name
Every label is synthetic, produced by one multimodal model, and the authors name annotation error as the first
limitation. The partial effects control only for dictionary concepts, so overlap with concepts outside the 256
is not penalised — they explicitly decline to call the estimate causal. Beyond what they say: the dictionary size
is set equal to the embedding dimension, which makes exact orthogonality arithmetically reachable and means the
central claim is tested only at the one width where it can be true; the readout number falls by .039 under the
change that reduces overlap, and no arm prices that trade; there is no held-out measure of whether the more
separable coordinates steer better, which is the motivating use case in the introduction; and the whole study is
one frozen vision encoder on one object-recognition dataset, with noun-phrase concepts rather than the abstract
or syntactic ones that interpretability work on language models would need.

## What we take from it
**A measure**: RMS off-diagonal overlap between unit directions is a cheap summary of
how much a basis is worth as a basis — non-negative by construction, with zero as a reachable floor — and it is
computable for any set of probes we ship without ground truth.
**A method**: joint ridge regression on a *dense* label matrix is the difference between a group-mean direction
and a conditional effect, and the density of the label matrix is the precondition — sparse tags read as absence.
**A framing**: separate confounding from overlap, because controlling for one does not remove the other. **A
warning**: a whitened or orthogonalised readout is not a decoupled model; the paper's .657 shows that rotating
readout axes to exact orthogonality recovers only part of what reshaping the underlying geometry does, so any
"we orthogonalised our features" claim in our own work has to be accompanied by an intervention test on the
space itself. **A shortcut worth stealing**: usage-profile clustering of surface labels (parse the co-occurrence
of each label across classes, not its spelling) is a cheap, model-agnostic deduplication of a concept dictionary.

## Tags
unit: direction
form: direction
method: probing | weight-analysis | other
eval: prediction/simulation | downstream-task | ablation
goal: understanding | control/editing
