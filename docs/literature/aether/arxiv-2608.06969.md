# Finding Usable Weight Mechanisms with Tiled SVD

- **Key:** arxiv-2608.06969
- **Authors / organisation:** Ash Manvi, Samreena Tajreen; Aquin Labs
- **Date:** 2026-08-07
- **Link:** https://arxiv.org/abs/2608.06969
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Dictionary methods such as sparse autoencoders produce feature atlases whose identity lives in the trained
codebook, not in any weight matrix of the network. The authors want the unit of interpretation to be something
read straight out of the weights, tied to the computation that actually writes into the residual stream. Their
proposed object is a "mount": a triple of trigger direction, write direction and singular strength taken from a
column-tiled SVD of a linear map. The larger goal is a weighting of weight-derived mechanisms by whether they
are used on distribution, so that a "mechanism found" claim carries an energy number rather than only a label.
They are explicit that they are not chasing human-readable concept names.

## What they studied

One model: `google/gemma-2-2b`, all 26 layers. Each decoder layer exposes seven linear maps, split by whether
the map's output is a residual write (`mlp.down`, `attn.o`) or not (`mlp.gate`, `mlp.up`, `attn.q`, `attn.k`,
`attn.v`). Data is the raw training split of WikiText-2, forwarded and then subsampled to 16,384 tokens with a
fixed seed. Unit of analysis: a per-tile singular mode of a weight matrix, i.e. a direction pair plus a scalar,
with site and layer metadata.

## How they did it

Each weight matrix's input columns are partitioned into tiles of width T (site-aware defaults: 512 for residual
and MLP maps, 256 for k and v, 128 for q with a 64 fallback), and each tile is factored on its own; the top k
modes per tile give (v, u, sigma) with u normalised. On real forwards, the trigger coefficient for a token is
the input slice dotted with v. Four constructions are compared under an equal number of mounts: tiled SVD,
SVD of the whole matrix (whose trigger spans all inputs), high-norm single columns, and a random unit
direction pair. Scoring uses a "full-write energy lift": the fraction of the site's write energy along u minus
the same fraction along a seeded random direction, where tile-local lift is reported as a trap because it
approaches one tautologically for one-column tiles. Coverage is measured by selecting the top eight active
mounts per token and least-squares-reconstructing the write. A causal check steers with alpha equal to two
after the post-attention or post-FF RMSNorm, and compares the mean last-token logit change over up to eight
texts against the unembed times u, by Spearman correlation and top-20 overlap. For `mlp.up` and `attn.v` the raw
module weights fail the residual-shaped criteria, so mounts are taken from effective maps: the raw up matrix
pre-multiplied by corpus-mean gate activations, and a ridge fit from site inputs to the mixed value output.

## What counts as an explanation here

A weight rule, not a description. A mount is (trigger, write, strength) read off a factorisation of a specific
matrix at a specific site, and its identity is that algebraic triple with its layer and site metadata. The
explanation is partial by design: there is no label, no dictionary of concepts, and no claim that the mounts
cover behaviour in the way an SAE atlas does. It does make predictions of a narrow kind - it predicts which
directions in a write are carrying energy on distribution, and what happens to the final logits when that
direction is added to the residual stream at a given depth.

## How they judged success

A pre-registered pass/fail suite with four chunking checks, one coverage check and one causal check. A1 requires
the tile's full-write lift to exceed the random direction's by a margin (0.005, or 0.002 on the effective
paths); A2 requires the tile to be no worse than column sampling by more than 0.002; A3 requires the SVD
identity sanity check to hold or to be uncorrelated with lift; A4 requires the tile to beat whole-matrix SVD
within a slack or ratio floor. B1 requires the coverage-versus-modes curve to peak above a site floor (0.25
residual, 0.15 other maps, 0.08 effective paths), to be close to the peak in the early window, and not to
collapse by more than 0.10 at the end of the sweep. C1 requires the steer-versus-unembed correlation of at
least 0.05 or top-20 overlap of at least 0.05, and is applied only to residual writes at layer six and above;
early layers still report the number but are not failed on it.

## What they found

All 182 site-layers pass, which is seven sites across 26 layers: 52 residual site-layers pass the full suite
and the remaining 130 pass the chunking suite alone. Tiling beats whole-matrix SVD, column sampling and random
on both residual writes at every depth except `mlp.down` at layer 25, where tile and whole coincide and the ratio
floor still admits it. On the sampled layers the tile lift is roughly an order of magnitude above column
sampling, with representative pairs such as 0.126 against 0.012 for `mlp.down` at layer 0 and 0.346 against
0.097 for `attn.o` at layer six, and `attn.o` reaching 0.383 against 0.102 at layer 18. Write coverage
saturates by one or two modes per tile and extra modes mostly add redundancy; on `attn.o` at layer 12 the curve
goes from 0.730 at one mode to 0.758 at two and is flat to 16. The steer-versus-unembed curve is monotonically
depth-dependent on both residual writes, with the final layer reaching about 0.91 for `mlp.down` and about 0.75
for `attn.o`, while the early band sits near zero. Raw `mlp.up` and `attn.v` fail the residual-shaped criteria and
pass only once mounted from their effective write maps.

## Limits and open problems they name

One model family and size only; a 16,384-token subsample of 86,109 tokens that may bias which mounts look
strong; mounts carry no semantic labels, so energy lift is explicitly not human meaning; steering uses short
texts, a fixed alpha, and last-token logits only; the layer-below-six waiver of the causal check is justified by
the observed depth curve but is described as a design choice; the `mlp.down` final-layer A4 result is marginal.
The authors concede that the novelty is thin against earlier SVD-of-weights work and position the durable
contribution as the measurement stack and the negative result about tile-local metrics.

## What we take from it

A measure and a warning. The measure: judge a weight-derived unit against a full-write energy baseline rather
than a local one, and compare chunkings under a matched budget against three named alternatives including a
seeded random direction - the same shape of control the folder keeps demanding at other levels. The warning:
tile-local lift is a tautology for narrow tiles, and the paper names it as its own first trap; any of our own
per-unit scores computed against a slice of the object that produced the score inherit the same failure. Two
second-order takeaways. First, the SVD identity check (correlation above 0.99, slope error under 0.05) is
reported as necessary but unable to separate used from unused mounts, which is a clean statement of why a
reconstruction check cannot stand in for a usage check. Second, the effective-path finding is the concrete
instance of a distinction the folder has stated abstractly: the matrix that is written in the checkpoint is not
the matrix that is used on distribution, and the gate average or the attention-value composition is part of
what must be read. Nothing here predicts behaviour per prompt; it predicts energy and steering geometry, and
the reply should not overstate it.

## Tags

unit: weights | form: direction | method: weight-analysis | method: decomposition
eval: ablation | goal: understanding
