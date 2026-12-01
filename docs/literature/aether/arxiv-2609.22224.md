# From Trait Vectors to Circuits: Tracing Refusal and Sycophancy Through Language Models

- **Key:** arxiv-2609.22224
- **Authors / organisation:** Oscar Miró López-Feliu; Maya Ozbayoglu; University of Amsterdam and Safe AI Netherlands
- **Date:** 2026-09-02
- **Link:** https://arxiv.org/abs/2609.22224
- **Kind:** paper
- **Read from:** full text (arXiv HTML v1: abstract, Sections 1-7 including 7.1 Limitations, the complete reference list skimmed, Appendix A on data splits and trait-vector specifications, Appendix B on the natural-margin metric and state-replacement variants, Appendices C and D on bootstrap protocol and evaluator prompts; Figures 1-4 read through captions only, no value taken off a plot)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Steering a model with a direction proves the direction changes behaviour; it says nothing about whether the model
computes that behaviour along the same pathway. The authors want to separate these two claims. They take a trait
direction that prior work has already shown to be effective, use it as a marker layer, and ask two different circuit
questions about it: which earlier edges build up the scalar the direction reads, and which later edges carry a
nudge of that scalar into predicted tokens. The larger goal is a predictive white-box account of a behaviour in
which "we can steer it" and "we know how it happens" are kept distinct and separately tested — with the authors
stating plainly that a circuit carrying an intervention need not be the circuit the unmodified model uses.

## What they studied

Qwen2.5-7B-Instruct only, run in bfloat16 through TransformerLens hooks. Unit of analysis: **graph edges between
additive component contributions** (attention outputs, MLP outputs, residual sources and experiment-specific
targets), plus the **scalar projection onto one unit direction** at a chosen layer. Two behaviours: refusal, using
the harmful-minus-harmless prompt direction at layer 15 (extracted from 128 harmful and 128 harmless PolyRefuse
prompts); and sycophancy, using two directions from the Persona Vectors data — a paired positive-minus-negative
final-prompt-position direction at layer 15 and a response-token-average direction at layer 20. Refusal is scored by
prompt-end log-odds and, in generation, by WildGuard refusal labels; sycophancy and coherence are scored separately
by GPT-4.1-mini with fixed evaluator prompts.

## How they did it

Five experiments per trait, one per causal question. (1) **Intervention baseline**: change the coordinate and measure
behaviour, to confirm the vector is causally effective. (2) **Reconstruction**: score edges upstream of the marker
layer with EAP-IG (five midpoint integration steps) against a corrupted endpoint — for refusal, the execution with
the refusal direction globally projected out at all layers; for sycophancy, a paired execution where only the
selected coordinate is replaced by its value from the matched negative-instruction run — and select a source-connected
subgraph that recovers that coordinate. (3) **Transmission**: generate steered and unsteered responses to the same
prompt, compare logits only at shared prefixes where the two endpoints prefer different next tokens, and score edges
after the source layer for carrying the recurrently applied intervention. (4) **Coordinate mediation**: ablate a graph
and restore either the clean scalar or the full clean state (refusal), or replace coordinate, orthogonal component or
whole state with the paired negative execution's values (sycophancy). (5) **Direct comparison**: discover an ordinary
input-to-output circuit for the same contrast and target, at equal edge budget, sometimes with source-to-target
connectivity required. Random controls match edge count and exclude learned edges; every reported interval is a
paired bootstrap over question identifiers.

## What counts as an explanation here

A **two-stage circuit graph cut at a named direction**: a compact reconstruction subgraph before the marker layer, a
compact transmission subgraph after it, and a measured statement of how much of the intervention — or of a natural
contrast — passes through the selected scalar. Explanations are explicitly partial and conditional on the stated
corruption: the authors call the upstream object a reconstruction circuit, not a formation circuit, because it is
defined relative to a projection intervention rather than to a natural harmful input. Prediction enters as F/N
(faithfulness/necessity) for a circuit on held-out prompts, and as free-generation behaviour under graph-only and
graph-ablated conditions.

## How they judged success

Faithfulness F = (metric of circuit-only minus corrupted) / (clean minus corrupted) and necessity N = (clean minus
circuit-ablated) / (clean minus corrupted), with the field's 85% faithfulness threshold cited from Hanna et al. and
values above 100% reported as overshoot rather than clipped. Behavioural endpoints: refusal rate and refusal log-odds
in free generation; judged sycophancy on a 0-100 evaluator scale on a 300-question held-out split and a 64-question
circuit-evaluation subset nested inside it. Controls: matched random graphs (edge count matched, usually
source-connected as well), coordinate-versus-state restoration, equal-budget direct subgraphs with and without path
constraints, natural-instruction contrasts, and orthogonal-component and whole-state replacements.

## What they found

Refusal behaves like a compact, restorable interface. Diagonal removal of the layer-15 direction moves mean
prompt-end refusal log-odds from 4.943 to -4.064; global projection moves it to -12.642. A connected reconstruction
graph of 699 of 260,956 candidate edges (0.268%) reaches F 98.84% and N 93.90% on 64 held-out prompts. Ablating a
3,000-edge ranked subgraph drops prompt-end log-odds to -9.734 while matched random graphs stay near 4.55-4.70, and
restoring only the layer-15 scalar returns it to 4.099 — 94.2% of the lost signal (95% CI 90.7-97.6%), the full state
returning it to 4.943. A recurrently steered trajectory yields an 8,000-edge transmission graph (4.12% of 194,117
downstream candidates) at F 87.05% and N 99.69%: graph-only propagation keeps refusal at 9.38% against 3.13% under
full steering, with random graphs transmitting nothing (98.44% refusal), and ablating the learned graph blocks
steering entirely. At matched budget the two-stage construction is more faithful than direct top-ranked subgraphs
at each of the four edge counts (70.49%, 84.45%, 84.87% and 85.61% against 54.85%, 73.63%, 74.39% and
71.10%) and the first comparably faithful connected
direct graph is about twice as large (21,605 edges at F 86.50%). In free generation, graph-only retention gives
90.63% refusal against 51.56% for the equal-budget direct subgraph, a gap of 39.06 points (95% CI 26.56-51.56).

Sycophancy behaves differently. Prompt and response directions are complementary controls (54.5% and 21.0% of the
positive-to-negative gap closed separately, 74.9% together), and a 2,998-edge graph transmits response-vector steering
faithfully (F 91.63%, N 99.68%) while random connected graphs give 0.15% and 3.19%. But coordinate reconstruction is
broad: prompt reconstruction crosses the 85% criterion only at 16,451 edges, the largest response graph evaluated
(14,656 edges) stays below it, and small connected graphs show only modest behavioural effect. Under natural
instruction contrasts, a 50-edge set cuts judged sycophancy from 80.19 to 45.87 yet reconstructs 8.7% of the
coordinate contrast. Most sharply, replacing only the layer-20 response coordinate removes 29.73% of the
instruction-induced margin, against 48.51% for the orthogonal component and 80.80 % for the complete state.

## Limits and open problems they name

One model and two trait distributions; direction extraction is sensitive to data, formatting, pooling, layer, sign
and intervention position; EAP-IG returns one high-scoring graph rather than a unique circuit, and edge counts are not
comparable across unmatched boundaries or targets. The refusal reconstruction is recovery after a projection, not
natural formation from a harmful input, and restoration is measured on one prompt-end logit. Two-stage-versus-direct
was run only for refusal. Compact sycophancy reconstruction graphs were behaviourally tested on eight questions. The
natural end-to-end reference lacks an equal-size behavioural random control, and state replacement measures a
teacher-forced stored-answer preference rather than free generation. Prompt and response interventions differ in
direction, layer, operator, token scope and first-token treatment, so their complementarity does not isolate timing.
Behaviour is measured by one fixed LLM evaluator, not human judges, and the authors leave the intrinsic dimensionality
of sycophancy undetermined.

## What we take from it

Four reusable pieces. **A method**: the five-question protocol (intervene, reconstruct, transmit, mediate, compare
directly) is a template for auditing any direction we claim is causally real, and the reconstruction/transmission
split cut at the marker layer gives our folder's first circuit-level reading of a concept vector. **A measure**:
restoring only the scalar after graph ablation, then reporting the recovered fraction beside the full-state
restoration, is the cleanest available test of whether a direction is sufficient for the behaviour that a graph
ablation removed. **A warning**: the 29.73-versus-80.80 comparison is the sharpest published statement that a
direction can be a strong control knob and a minority of the natural mechanism — every steering entry in this
folder should carry the orthogonal-and-whole-state decomposition beside its steering effect. **A shortcut**: the
shared-prefix transmission target, comparing logits only where two trajectories prefer different next tokens, avoids
the confound of comparing unrelated tokens after divergence, and is cheap to adopt.

## Tags

unit: direction | circuit | layer
form: direction | graph | causal-abstraction
method: attribution | patching | ablation | steering | circuit-discovery
eval: patching | faithfulness | completeness | ablation | downstream-task
goal: understanding | safety/auditing | evaluation-of-methods
