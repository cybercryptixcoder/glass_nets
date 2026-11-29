# Hierarchical Neural Story Generation

- **Key:** arxiv-1805.04833
- **Authors / organisation:** Angela Fan, Mike Lewis, Yann Dauphin; Facebook AI Research, Menlo Park
- **Date:** 2018-05
- **Link:** https://arxiv.org/abs/1805.04833
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Open-ended text generation has no single correct continuation, so the usual recipe - condition a sequence
model on an input and score n-gram overlap with a reference - has nothing to score against. The authors want a
setting where a model must *plan* before it writes: given a short premise, produce a story that stays on that
premise across hundreds of words. Their diagnosis of why standard sequence-to-sequence models fail is the part
that matters for us: the dependency between a prompt and a story is weak and underspecified, so the model
optimises the easy local dependencies and quietly degenerates into a plain language model that ignores its
input. The paper is aimed at (a) supplying data for that setting, (b) making the input dependency strong
enough to be measurable, and (c) building evaluation that separates fluency from topicality.

## What they studied

A scraped corpus from a public writing forum: just over 300,000 story/prompt pairs (the paper prints 272,600
train, 15,138 test, 15,620 validation), prompts averaging 28.4 words and stories 734.5 words, truncated to
1,000 words with vocabularies built from words appearing more than ten times (19,025 prompts, 104,960 stories).
Units of analysis are the **model's own conditional likelihoods and its cross- and self-attention maps**, plus
the **fusion gate weights** that decide how much of a second model's hidden state is used at each timestep.
The word "hidden state" here is an internal quantity they compute with and log, not something they probe.

## How they did it

Two levels of generation. First a prompt is written by a gated convolutional language model; then a
convolutional sequence-to-sequence model writes a story conditioned on that prompt. Three additions are stacked
and each is measured against the preceding stack: (1) a self-attention layer in the decoder whose queries, keys
and values come from gated deep networks rather than linear projections, with each head reading a **different
downsampled time scale** (head one every token, head two every second token, and so on) and with an allowed
"attend to a zero vector" option so the model can opt out of the past; (2) **fusion** - a second seq2seq model
trained on top of a frozen pretrained one, where a sigmoid gate is computed from the concatenation of the two
models' hidden states at each step and the two states are mixed through it, which the authors describe as
boosting or residual learning; (3) a full hierarchical arm where both the prompt and the story are model-written.
Generation is top-k sampling restricted to the ten most likely candidates, with a temperature tuned per model;
every story is 150 words. Evaluation is a perplexity table for each stack, a **prompt-ranking** metric -
decode one story under nine random prompts plus the true one and ask whether the true prompt gives it the highest
likelihood, over 1,000 test stories per model - and two crowd studies: a three-way prompt-and-story pairing task
(105 stories per model, 15 judges per item) and a blind pairwise preference between a plain language model's
story and a hierarchically generated one (400 pairs, 5 judges each).

## What counts as an explanation here

Not an explanation of a network's internals in our sense. What the paper offers is **(a) a generative structure**
that makes the input dependency explicit (write a plan, then write against the plan), **(b) a behavioural probe**
of that dependency - prompt ranking, which is a likelihood comparison on the model's own outputs and can be run
on any model without touching its weights, and **(c) a gate trace**, an interpretation of *which* of two models
spoke at each timestep, argued from plots rather than measured as a circuit. It is partial by design: the paper
claims the fused model "focuses on the prompt", and supports it with a figure showing the fused model's gate
weight being higher on prompt-salient words in one example story, plus a human byte.

## How they judged success

Perplexity on validation and test for every architecture (with parameter counts printed beside each row, which
lets a reader check that the gains are not all buying parameters); prompt-ranking accuracy; human pairing
accuracy; human preference share in a blind pairwise test; and a copying check - the mean longest common
subsequence between a generated story and any training text, computed on 500 generated stories, as a defence
against the model simply retrieving memorised text. The nearest-neighbour retrieval baseline is a well-chosen
control: it is given the same task and cannot generalise beyond the training set, so the generative models are
measured against a system with a hard ceiling.

## What they found

The attention stack improves perplexity monotonically at each addition (45.27 validation for the plain
convolutional seq2seq down to 37.37 with the full gated multi-scale version; test 45.54 to 37.94), and the paper
summarises the combined effect with the fusion arm as a nine-point perplexity reduction over the baseline. The
fusion model reaches 36.08 / 36.56 and beats an ensemble whose parameters total 270.3 million (36.63 / 36.93)
while itself carrying 255.4 million - so the win is not a parameter win - and the ensemble shows no benefit at
all on the prompt-pairing human measure, where fusion adds about seven points of pairing accuracy. Human judges
prefer the hierarchical model over the plain
language model 67.32% to 32.68%. On copying, the fusion model's longest common subsequence is 8.9 words against
10.2 for the baseline, and the retrieval baseline by construction copies whole stories. The prompt language
model, the paper notes, produces generic prompts that often begin with the same stock phrase, which is a
limitation of the plan-writing half that the hierarchical arm inherits.

## Limits and open problems they name

Sampling from a fixed top-k produces tokenisation-level breakage and repetition, and the model is described as
over-weighting what it produced most recently. Generated prompts are bland relative to human ones. The
encoder-decoder attention maps, unlike those in translation, look similar across decoder timesteps and fixate
on salient prompt words; the authors report this as an observation and offer no account of it. Beyond what they
say: **the prompt-ranking accuracy metric is specified in full - one true prompt against nine distractors, a
thousand stories per model - but its values are never printed anywhere in the body; they live only in Figures
5 to 7, which this version serves as captions without data, so the automatic topicality number cannot be
recovered from the text and is not quoted in this entry.** The sampling rule is fixed at ten candidates across
every model, so no arm varies the decode rule and the "we use sampling rather than beam search" claim rests on
cited prior work rather than a matched comparison in this paper; perplexity differences of a few tenths separate
the fusion model from a larger ensemble and no seed, repeat or interval is reported on any cell; and the human
preference study compares hierarchical generation to a language model, not to a seq2seq model given a
human-written prompt, so the 67% figure bundles the plan step with the conditioning step.

## What we take from it

**A framing and a probe.** (1) *The probe is the reusable piece:* prompt ranking is a black-box test of whether
an output actually depends on its input - decode the same output under a few distractors and check that the true
input wins - and it needs no weights and no reference text. That is exactly the shape of a cheap behavioural
check we can run beside any white-box claim, and it is robust where n-gram scores are meaningless. (2) *A
warning:* the paper's own diagnosis - a model conditioned on a weak input quietly becomes a language model -
means a likelihood-only evaluation cannot detect the failure, because the degenerate model scores *better* on
perplexity. Any measure we ship must be of the input-dependency kind, not of the marginal-quality kind. (3) *A
pattern:* the gate trace is offered as an explanation of which sub-model acted, and it is argued from one example
plus a paraphrase; treat per-timestep gate averages as a candidate mechanism to be tested, never as the mechanism.
(4) *A control worth copying:* printing parameter counts beside every architecture row, and reporting a copying
statistic against training text, are two cheap controls that make a generative claim much harder to fake.

## Tags

unit: whole-model | layer
form: description | program
method: other | training-interpretable
eval: human-rating | prediction/simulation | downstream-task
goal: understanding | evaluation-of-methods
