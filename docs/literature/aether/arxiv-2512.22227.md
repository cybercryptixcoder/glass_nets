# Hierarchical Geometry of Cognitive States in Transformer Embedding Spaces

- **Key:** arxiv-2512.22227
- **Authors / organisation:** Sophie Zhao; School of Computer Science, Georgia Institute of Technology (single author)
- **Date:** 2025-12-23
- **Link:** https://arxiv.org/abs/2512.22227
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Sentence embeddings are known to carry geometric structure, but whether that structure lines up with an ordered,
human-defined scale of psychological-state categories has not been tested. The author wants a scheme in which
states are graded rather than flat categories, and asks whether fixed sentence vectors place sentences along a
one-dimensional low-to-high axis in the order the annotations claim. Two questions are separated: can a scalar
annotation be regressed out of the vector, and do the seven discrete buckets confusable only with their
neighbours? The larger goal named in the conclusion is reading "regions" of embedding space as handles for
analysis and for steering generation.

## What they studied
Three frozen sentence encoders in inference-only mode: `BAAI/bge-large-en-v1.5`, `all-mpnet-base-v2`,
`all-MiniLM-L6-v2`, embeddings L2-normalised, pooled the default way. Data: 480 short first-person English
sentences (seven bands of equal stated size) annotated by the single author
with a band label and a continuous score from -5 to 5; band names run Shadow, Striving, Conflict, Activation,
Growth, Clarity, Unity. Unit of analysis: one vector per sentence (a pooled document-level representation),
grouped by annotation, with no layer, token or component inside the encoder inspected.

## How they did it
Each sentence is encoded once and the matrix is treated as fixed. Three probes are fitted on 80/20 splits,
averaged over 30 distinct seeds: ridge regression for the scalar score, a two-hidden-layer MLP regressor for
the same target, and multinomial logistic regression for the band. Split-averaged R², MSE, accuracy and
weighted F1 are reported per encoder. A TF-IDF representation is run through the same probes as a lexical
baseline. The core inferential step is a Monte Carlo label-permutation test: band labels (or scores) are shuffled
with the embeddings held fixed, the identical probe protocol with the identical split seeds is re-run on each
permuted copy, 200 permutations are drawn, and a one-sided smoothed p-value is computed against the observed
mean statistic. Significance is tested on the strongest encoder only, with the linear probes only. Geometry is
visualised by 3D UMAP (cosine distance, 20 neighbours, minimum distance 0.1, fixed seed) coloured by score, and
error structure is inspected in per-band confusion matrices for one representative split.

## What counts as an explanation here
Not a mechanism and not a causal claim. The explanation is a decodability statement plus an ordinal-geometry
statement: a probe recovers a scalar and a band from the vector, better than a lexical baseline and better than
shuffled labels, and the *pattern of errors* is local (neighbouring bands confuse, distant bands do not), which
is offered as evidence that the space is graded rather than categorical. It is explicitly partial: the author
twice states that probing measures recoverability and does not show the model represents the attribute explicitly.

## How they judged success
Held-out ridge R² and MSE (30 splits), held-out accuracy and weighted F1 (30 splits), a TF-IDF arm through the
same probes, a label-permutation null with 200 draws and a smoothed one-sided p-value, and adjacent-versus-distant
confusion counts. No interval, no seed spread is printed for any headline number; the 30-split averaging is the
only variance control shown.

## What they found
Score regression is strong everywhere and improves with encoder size: ridge R² 0.808 / 0.750 / 0.671 and MLP R²
0.830 / 0.769 / 0.698 for BGE / MPNet / MiniLM, with MSE falling alongside (1.824 / 2.373 / 3.118 ridge). Band
classification is weaker but above chance: accuracy 0.779 / 0.774 / 0.717 and weighted F1 0.766 / 0.764 / 0.703.
TF-IDF through the same probes gives roughly R² 0.40 and weighted F1 0.43, so the transformer arms beat the
lexical arm by a wide margin. Both permutation tests reject at the smallest value the budget can produce:
p ≈ 0.00498 for score and tier, which the author notes is one in 201 with 200 permutations. Confusion matrices
on BGE show errors between adjacent bands (Activation/Growth, Growth/Clarity) and almost none between distant
ones, and UMAP shows a smooth low-to-high gradient in BGE, more overlap in MPNet, dispersion in MiniLM. Nonlinear
probes beat linear ones by a small margin everywhere (largest, MLP R² 0.698 against 0.671 on MiniLM), which the
conclusion reads as a mostly linear organisation with some nonlinear residue.

## Limits and open problems they name
One annotator and 480 sentences, so both the labels and their reliability are subjective and untested by
agreement statistics; short English sentences only. Probing is not causation and says nothing about whether the
model carries the attribute as a variable. Future work listed: multi-annotator agreement, other taxonomies,
larger and more naturalistic corpora, other languages, intermediate layers, and generation-time dynamics.

## What we take from it
The permutation test is the instrument this folder asked for in runs 1123-1126, applied here to a **continuous
annotation** rather than a categorical one, and applied to an **encoder's pooled document vector** rather than a
residual stream. Three things are worth carrying, one of them cautionary.

The cautionary lesson is the p-value floor. With 200 permutations the smallest attainable one-sided p-value is
0.00498, and both tests report exactly that, so the results establish "better than every draw of the null" and
nothing about effect magnitude or tail shape. The entry's rule: **a permutation p-value is quoted with its
budget, and a p-value equal to the budget's floor is written as "no null draw reached the observed statistic",
never as a measured probability** - report the null's mean and spread beside the observed statistic instead,
which is the only quantity that keeps information when the test saturates. The null also fixes the scale of the
result: seven bands at these sizes put chance accuracy near one in seven, while the observed values sit in the
low 0.7s, so the gap, not the p, is the quantity to carry forward.

The second lesson is what the test does and does not rule out. Shuffling labels destroys only the
label-embedding association; it leaves whatever the dataset's own structure produces. The TF-IDF arm at R² 0.40
is a large chunk of the same structure reachable from word counts alone, and it appears in the paper only as a
baseline, not as a second null. Rule: **when a permuted-label test passes, a second arm that shares the
annotations but replaces the representation (here TF-IDF, elsewhere surface features) is reported as the honest
lower bound on structure the annotations induce on their own** - a separation that survives the second arm is
the part that belongs to the model.

The third is a direct addition to the folder's ordering claims. Bands confuse only with their neighbours, and the
probe ranking tracks encoder capacity in the same monotone order for both regression and classification, which is
exactly the "coarse global order, ambiguous local boundary" shape that run 1124's bathtub error curve produces
for arithmetic. Rule for our templates: **an ordered annotation is tested with both the scalar and the categorical
probe, and the categorical arm is reported as a confusion matrix averaged over splits so that errors are counted by
distance between true and predicted label** - adjacency-concentrated errors are the replication criterion; a
high-F1 classifier whose errors are uniformly scattered has found categories, not an axis.

I do not adopt the paper's "region of embedding space as a safety or steering handle" framing: the whole analysis
is one pooled vector per sentence, and nothing in it shows an intervention direction, so steering claims remain
untested here.

## Tags
unit: whole-model | form: probe | method: probing | eval: prediction/simulation | goal: understanding
