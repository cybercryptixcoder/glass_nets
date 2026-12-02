# Structured Decoding of World States from Language Model Representations

- **Key:** arxiv-2611.41360
- **Authors / organisation:** Binwen Liu (single author; no affiliation listed on the paper)
- **Date:** 2026-11-30
- **Link:** https://arxiv.org/abs/2611.41360
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Asking a model one question at the end of a story only samples a final snapshot of what it represents. The authors want to know whether a frozen language model's hidden states support *reconstruction of the whole changing state* — which entity moved when, which attribute stayed put through unrelated sentences, and which entities are coupled by carrying. They ask this as a decoder-design question rather than an accuracy question: given the same frozen representations, what does the choice of read-out (independent per-sentence probe, chain CRF with static or event-conditioned transitions, bidirectional sequence encoder) together with the choice of supervision (predict the target directly, or predict intermediates and compose them by a fixed rule) actually let you recover? The larger goal is a read-out whose success tells you something about the model rather than about the decoder — and the paper ends by concluding that the two are hard to separate.

## What they studied

Unit of analysis: **sentence-final hidden states** of frozen causal language models, one vector per story sentence; targets are three families of state variables (person location, object holder, object location) over bAbI tasks 2 and 3. Models: Qwen2.5-0.5B, 1.5B, 3B and 7B-Instruct (layer 14 comes from the 7B in the main results; middle layers generally) and Llama-3.1-8B-Instruct. Decoders evaluated: linear, a per-sentence MLP with one 512-unit hidden layer, a BiLSTM (256 hidden per direction), a two-layer Transformer (4 heads, width 256), and chain CRFs whose unary and (optionally) pairwise potentials come from any of those encoders, plus a post-hoc HMM built from training-label transition counts.

## How they did it

They pool the official train and test splits of each bAbI task, deduplicate by full event sequence, and re-partition at story level into 2,800 train, 400 validation and 1,200 test stories. A deterministic simulator parses move, pickup and drop events and writes the true state after *every* sentence, including sentences that mention no tracked entity. Every story uses four people, three objects and six rooms, with `unknown` and `nobody` as explicit states. The frozen LM reads the story after a fixed introductory prompt, and the decoder consumes the hidden state at the final punctuation of each sentence. Two decode paths are compared. **Direct**: predict object locations from the labels of object locations. **Compositional**: train one chain model on person locations and another on object holders, then recover object location by a fixed rule — if the object is held, its location is its holder's predicted location; if not held, carry the previous object location forward — either hard (from Viterbi paths) or soft (a factorised recurrence over chain marginals). Chain CRFs come in two variants: a static transition matrix learned from counts, and a conditional variant that adds a pairwise term computed from the current hidden state, so transitions can differ on a movement sentence and on an unrelated one. Inference is evaluated three ways: offline Viterbi, forward–backward smoothed marginals, and strictly causal forward filtering. Selection is by validation step accuracy with early stopping; results are means over three seeds (two for the subsampled training-set sweep).

## What counts as an explanation here

A **structured read-out**: a probabilistic sequence model over hidden states whose factors are named (unary potentials per sentence, transition potentials, and an explicit relational composition rule). It is a probe in the classical sense — frozen model, trained read-out — but with the temporal and relational structure of the task made explicit in the decoder rather than left implicit inside a larger classifier. It is explicitly *not* offered as an account of how the model computes the state; the authors say so in their limitations.

## How they judged success

Step-level accuracy over all object–sentence pairs (including `unknown`), whole-story exact match (every object correct at every valid step), and accuracy split into **change steps** and **persistence steps** so that inertia cannot masquerade as tracking, plus predicted state changes per 100 transitions. Sanity checks on the labels: the simulator agrees with all 11,000 original current-object-location answers in task 2, and feeding gold intermediate states through the composition rule reproduces every test object-location label. Data-efficiency is tested by subsampling train stories (280, 700, 1,400, 2,800); generalisation is tested by training on task 2 and testing on the longer task 3. Baselines are the independent probe and the post-hoc HMM with the learned classifier's emissions. **The decisive control**: rerun the best decoder on *current-sentence input embeddings only*, with no contextual hidden state.

## What they found

Direct object-location decoding is weak: a linear probe reaches 42.0 percent step accuracy and 0.0 percent story exact match; an MLP with conditional CRF transitions reaches 51.5 percent (1.7 percent story); a BiLSTM with independent outputs 58.1 percent; a Transformer with conditional transitions 77.5 percent (24.2 percent story). Composing through intermediates helps enormously but only when transitions are event-conditioned: a compositional MLP with independent heads gets 46.2 percent, with a static transition matrix 67.4 percent, and with conditional transitions 98.1 percent step and 82.8 percent story exact match — while the underlying chains jump to 98.7 percent for person locations and 99.4 percent for holders. Bidirectional encoders do well even without a transition head (compositional BiLSTM 99.6 percent step, 92.3 percent story), and a conditional CRF tightens story exactness to 93.3 percent for the BiLSTM and 92.3 percent for the Transformer. Inference mode barely matters for the MLP: hard Viterbi 98.1, soft smoothed 98.0, and strictly prefix-only filtered soft composition 97.3 percent. Sample efficiency is high (81.5 percent for the MLP-CRF and 89.4 percent for the BiLSTM at 280 stories) and feature source barely matters (97.2 to 98.7 percent across all five models). Then the control: **current-sentence embeddings only reach 98.5 percent, versus 98.1 percent from the frozen 7B's layer-14 states.** High reconstruction accuracy therefore does not show that the language model carries or computes the state — a per-sentence decoder with conditional transitions and an exact composition rule can reconstruct the trajectory from local event cues alone.

## Limits and open problems they name

The context-free control is the headline limitation and the authors state it plainly: the structured decoder can itself accumulate cues across steps and execute the relational rule, so the strong numbers are joint evidence about representations, intermediate supervision and decoder inductive bias, not about the model. Direct versus compositional is also *not* a single-factor ablation — the pipelines differ in supervision, parameter count and access to a hand-written rule, so the comparison is between systems. The benchmark is synthetic, with a narrow vocabulary and deterministic mechanics, and the pooled/deduplicated split is not the official one; the task-2-to-task-3 test mixes length generalisation with a distribution shift. Main Viterbi and bidirectional results see future sentences; soft composition assumes independence across chain marginals. Pretraining exposure of the five models to bAbI is unknown. The authors say establishing that models *use* world states internally needs causal interventions and more naturalistic narratives. Also noted: feature files and weights are not shipped.

## What we take from it

- **The negative control we should default to.** Every structured read-out in this folder should ship a version trained on the input alone (or on a shallow, non-contextual feature). If that version matches the contextual one, the read-out is measuring the decoder's ability to aggregate, not the representation. Here the gap is 0.4 points — the finding is that the benchmark cannot support the representational claim at all.
- **Change steps versus persistence steps as a required split.** Aggregate accuracy rewards a decoder that simply predicts "unchanged". Reporting the two separately is the cheapest available falsifier for any temporal read-out, and it is what makes "98.1 percent" interpretable rather than decorative.
- **An explicit relational composition beats a bigger probe.** Factoring a target into intermediates with a fixed rule moved accuracy from 51.5 to 98.1 percent at roughly twice the parameters, while a 1.9M-parameter model could not reach it directly. For our own white-box model this is a design pattern: put the known structural rule in the read-out as a factor and learn only the parts you do not know, rather than asking one head to rediscover the rule.
- **Event-conditioned transitions as the cheap version of "when does the state change".** A static transition matrix encodes persistence but cannot tell a movement sentence from an unrelated one; a pairwise term computed from the current representation supplies the gating. This is a small, reusable component for any read-out over sequences.
- **Warning on the whole class**: this paper is the folder's clearest demonstration that a probe's accuracy is mostly a property of the probe family plus supervision. It should be cited whenever we are tempted to read a probe score as a statement about internal state.

## Tags

unit: direction
form: probe
method: probing
eval: prediction/simulation
goal: understanding
