# Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior

- **Key:** arxiv-2612.03353
- **Authors / organisation:** Alexander Brady, Tim Eilers, Junling Wang, Mubashara Akhtar; ETH Zurich
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03353
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Text-to-image attention maps are routinely read as evidence of which pixels a vision-language model's
answer rests on — in debugging, in audits, and in the growing literature that rewards better attention
localisation and reports downstream gains with it. That practice presumes a link that is usually
untested: that where the model looks is what it uses. The authors ask the causal version of the question
on a single instrument: if localisation is improved and nothing else about training is allowed to vary, does
grounded behaviour improve with it? The larger goal is to settle whether an attention map may be treated
as a witness for grounding, which matters directly to anyone building a white-box account of a network
from its internals — an attention map is the cheapest white-box readout a multimodal model offers, and if it
can be moved arbitrarily without the output moving, it is not an account of behaviour.

## What they studied

One model, LLaVA-1.5-7B (`llava-hf/llava-1.5-7b-hf`), post-trained on COCONut-PanCap, which pairs COCO
images with detailed captions carrying token-level links to panoptic segments; the last 10,000 annotated
images are held out. The unit of analysis is an **attention-derived saliency map per grounded caption
token**: the pre-softmax text-to-image scores of a caption token, averaged uniformly over all decoder
layers and heads, reshaped onto the patch grid, upsampled and normalised into a distribution over pixels.
The vision tower and projector are frozen unless stated; the language decoder is trained.

## How they did it

The intervention adds one term to the captioning loss: a forward KL divergence between the saliency
distribution of each grounded token and a uniform target over its annotated mask, so attention is pushed to
cover the whole referent rather than its most discriminative patch. Everything else is held fixed against a
fine-tuning-only control that shares data, initialisation, seed, captioning objective and optimiser and
differs only in the weight on the new term (a half versus zero). Training length is swept from about a
quarter to about three epochs to produce models with graded localisation, on the assumption that if
localisation is sufficient for grounding, performance should climb with it. Two wrong-target controls keep
every setting and change only the target: one substitutes a mask from another image in the batch
(preserving mask size), one rotates each mask by 180 degrees (preserving within-image consistency). A
component ablation trains the projector alone versus the decoder alone versus both; a rank sweep replaces
full fine-tuning with adapters of rank 4, 16 and 128; a loss-weight sweep runs the alignment weight from
0.05 to 5; and a drift analysis measures each weight tensor's relative change, aggregated by layer and by
attention head, checked for reproducibility across configurations. A last appendix repeats every
localisation measurement at the *predicting* position rather than at the grounded token's own position.

## What counts as an explanation here

Not a feature dictionary and not a circuit. The explanatory object is a **saliency map per token plus a
causal claim about what that map licenses**: the paper's contribution is to show that the map, as a
readout, is not sufficient evidence for the behaviour it is used to explain. It is deliberately partial —
the authors say the aligned maps may still serve as a diagnostic precisely because they are explicitly tied
to annotation, but they decline to claim the maps predict anything downstream. Mechanistic content is
limited to a *where was it absorbed* answer: which trainable component carries the localisation gain and
which heads drift together.

## How they judged success

Two axes, kept separate by design. **Intrinsic localisation** on the held-out grounded split: Attention
Mass Ratio (saliency mass inside the mask divided by the mask's area fraction, so one is uniform), Average
Precision (pixel ranking), and Normalized Scanpath Saliency (within-mask saliency relative to the map's mean
and variance). **Downstream behaviour** zero-shot through the LMMs-Eval harness: CountBench, CV-Bench 2D and
3D, MMStar, MMVP, SalBench O3, POPE, VLMBias (accuracy and bias rate), plus validation cross-entropy.
Comparisons at the shared operating point are paired on shared examples with a 95 percent percentile
bootstrap over examples and a two-one-sided-test equivalence margin of plus or minus 3 points; three seeds
are run for the two 800-step conditions; and a per-question analysis on 1,927 TallyQA counting questions
models correctness on localisation, adjusted for count and mask area with image-clustered errors, and
separately models the *change* in correctness on the *change* in localisation.

## What they found

Localisation moves enormously and downstream behaviour does not. Attention Mass Ratio rises from 10.9 at
200 steps to 17.8 at 2,400 steps against a base of 1.52 (about twelve times the base), with Average
Precision 0.67 to 0.75 and Normalized Scanpath Saliency 2.62 to 3.05, while every fine-tuning-only control
stays near 2.00 / 0.32 / 0.92. On the eight benchmarks the aligned models sit within a point or two of both
base and control everywhere, and the stepped comparison shows the model that localises better (17.8 against
15.2) is not separated from the one that localises worse. The rotated-mask control pushes attention *below*
uniform on the true referents (0.89) and the shuffled control barely fits its own targets (1.02); neither
moves any benchmark consistently, and the rotated run even lowers the VLMBias bias rate to 36.9 from 43.7
without gaining accuracy (16.1 against 17.0) — a lower bias score without attention on the right regions.
On the counting set, alignment raises Attention Mass Ratio on the queried object from 1.52 to 6.18 while
accuracy is 53.3 against 52.6 percent; raw correlations with correctness never exceed 0.08 in absolute
value; and per-question changes in localisation do not predict changes in correctness (smallest p is 0.12,
and the counts are 123 fixed and 137 broken out of 1,927). Where the update lands: the decoder alone
recovers nearly the whole gain (15.2 against 15.6 with the projector also trained, versus 2.35 for the
projector alone), drift is spread across all 32 layers but concentrated by head (per-layer Gini up to 0.44
against 0.13 across layers, and the top head at layer 11 moves 3.6 times its layer's mean), the same heads
recur across configurations well outside chance, and rank-4 adapters reach comparable localisation. Pushing
the alignment weight to 5 improves localisation still further while degrading validation and downstream
performance, so stronger localisation can coexist with a worse model.

## Limits and open problems they name

One model family, one training distribution, one supervision objective; other models, data, or
inference-time attention steering could couple the two differently. The equivalence claim is about
benchmark scores at one operation point, and the small shifts that do appear on individual benchmarks are
not all attributable (LoRA runs use a learning rate ten times larger, which the authors say prevents
attributing them to localisation; two adapter runs score anomalously low on counting through answer-format
conflicts with the benchmark parser). Drift is a proxy for where adaptation happens, not for functional
importance. The per-question analysis is counting only, and most of its questions use images that were in
training. Whether the aligned maps are more reliable for interpretation and debugging is left to future
work.

## What we take from it

Three things. **A validation protocol for any internal readout we treat as a witness:** build a matched
control that differs from the treatment in exactly the one term being credited, add a control that drives
the readout in the *opposite* direction, and require the behaviour to follow the readout in both. If the
output is flat while the readout moves across an order of magnitude — and flat when the readout is
deliberately destroyed — then the readout was a writeable surface, not an account. **A form of report we
should copy:** intrinsic and behavioural measurements on the same axes, with the paired interval and an
equivalence margin, so "no significant difference" cannot be quietly read as "no effect" in either
direction. **A concrete warning for our own probes:** a probe can be trained to fit a human-legible target
with a small update concentrated in a few heads and still not touch the computation that produces the
output; before we report a feature, direction or attention pattern as the mechanism of a behaviour, we must
show an intervention on *it* that moves the behaviour, not merely an intervention that moves *it*.

## Tags

unit: head | layer | feature
form: description | probe
method: probing | training-interpretable | weight-analysis | attribution
eval: ablation | downstream-task | faithfulness | benchmark
goal: understanding | evaluation-of-methods | safety/auditing
