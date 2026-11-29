# A Stable and Effective Learning Strategy for Trainable Greedy Decoding

- **Key:** arxiv-1804.07915
- **Authors / organisation:** Yun Chen, Victor O.K. Li (The University of Hong Kong); Kyunghyun Cho, Samuel R. Bowman (New York University)
- **Date:** 2018-04
- **Link:** https://arxiv.org/abs/1804.07915
- **Kind:** paper
- **Read from:** full text (arXiv HTML v1: abstract, S1-6 including Related Work and Conclusion, complete references; no appendices; Tables 1-5 read cell by cell, Figures 1-4 through captions and the prose that restates them; all 123 math spans read from their alttext)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Beam search buys quality over plain greedy decoding at a large cost in decoder runs, which matters most where latency matters (their example: on-device translation). Their target is a decoder that is still greedy at test time but produces the quality beam search would have produced. The route is an added actor module that nudges the decoder's hidden state between steps. The paper exists because the obvious predecessor, which trains such an actor by policy gradient directly on the target metric, was reported to be unstable. So the contribution is as much a training recipe as an architecture, and the framing is explicitly that the act of choosing can be learned and then run at the price of not choosing.

## What they studied

Three machine-translation architectures (an RNN with Luong attention, ConvS2S, and a Transformer) on three corpora in both directions: IWSLT16 German-English, WMT15 Finnish-English and WMT14 German-English, with BPE subword segmentation and cased tokenised BLEU. Unit of analysis: **the decoder hidden state at each step**, plus the attentional context vector and the actor's action vector added to it. The actor is one of four small forms (one- and two-hidden-layer feedforward, GRU, gated feedforward). No neuron, head, direction or feature is inspected.

## How they did it

Keep the trained translation model frozen. For each training source sentence, run the base model with a wide beam and keep the single candidate in that list that scores best against the gold reference under a target metric such as sentence BLEU, NIST, negative TER or METEOR. The kept sentences form a pseudo-parallel corpus. Train the actor by ordinary backpropagation to raise the likelihood of that corpus's targets under the actor-augmented decoder, which is where the RL objective is replaced by plain supervised learning on a corpus that has already been filtered by the metric. Several variants of corpus construction are tried: keep the top-scoring candidate, keep everything the beam produced, keep only candidates above what base greedy scored, or mix the top candidate with the original parallel corpus. At test time the actor runs at every step of greedy decoding. They also report an arm where the whole base model, not an actor, is retrained on the same corpus, and an arm where the actor is stacked under a narrow beam.

## What counts as an explanation here

**A replacement component with a causal role.** The explanation of a behavioural difference between greedy and beam is local: a small network that reads the decoder state and the source context and writes a bounded correction into that state, so the correction itself is what carries the change. It is not claimed to be interpretable in content — they read the *norm* of the action against the norms of the state and context, and nothing finer. Prediction: the shipped model predicts greedy output given a source, and the entry's interest is that the intervention is a state edit that can be switched on and off.

## How they judged success

BLEU on the three test sets, in both directions, against two controls taken from the same base model: plain greedy decoding and beam search with four hypotheses. Speed in tokens per second on CPU, sentence by sentence, no mini-batching, so the actor's overhead is included. Secondary measures: word-level likelihood of each arm's outputs under the base model and under the augmented model (Table 4), and two alternative metrics, METEOR and TER, printed per objective (Table 5). Ablations over actor architecture, teacher beam size, corpus construction and decoding objective. No human evaluation, no seed repeats, no confidence intervals anywhere.

## What they found

Across all six language pairs and all three architectures the actor-augmented greedy decoder lands just below beam search of four and well above base greedy, while decoding faster than the beam it is compared with. Their summary claim is that in most settings beam search can therefore be replaced by greedy with little or no loss. Stacking the actor under a small beam adds a further point or so in most cells and is the best row in the table in a few.

The likelihood column is the sharpest result in the paper, and it inverts. Outputs from the actor-augmented decoder are scored *less* probably by the original model than base greedy's outputs are, and much *more* probably by the augmented model. The authors read the inversion directly: the correction steers the model away from the sequence its own likelihood prefers and towards a sequence the metric likes, which is exactly the disagreement between likelihood and quality they opened with. The action norm plot supports the "nudge not overwrite" reading — the action's norm converges to a value well below that of the hidden state.

Corpus construction matters and the permissive arm is the loser: keeping every candidate the wide beam produced is the worst of the four constructions, because the beam list contains candidates far from the gold translation. Teacher beam size shows gains that flatten past roughly 35. Actor form barely matters; a recurrent actor adds nothing over a feedforward one, which the authors attribute to the decoder already carrying recurrence. Retraining the whole base model on the same corpus matches the actor but at far greater training cost, which is the argument for the small module. Under three different training objectives the augmented decoder scores best on the objective it was trained on, but since the three metrics are correlated the spread is small; the TER arm gets a lower TER than beam search on the base model.

## Limits and open problems they name

Their own stated limit is scoped: the method is architecture-agnostic and metric-agnostic, and they call for more ambitious model-metric pairs as future work. What is not stated but is visible in the tables: the actor never actually reaches beam search's asterisks except in a handful of cells; every comparison is a single training run with no spread; the corpus is built by scoring beam candidates against the *reference*, a sentence-level BLEU proxy whose optimism as a selection reward the paper does not discuss; BLEU-as-teacher is exactly the metric whose weakness the introduction cites as motivation; and the actor's correction is never inspected for content, so what it encodes is unknown.

## What we take from it

- **Method**: a clean template for learning a state edit that stands in for a search process. Freeze the network, mine a corpus of the outcomes the expensive process would have produced, filter it by the criterion you care about, then train the cheap replacement on it. The intervention is inside the forward pass and off by default.
- **Measure**: **likelihood under the unmodified model, printed beside the target metric, is the receipt for an intervention on the objective rather than on the task.** The arm that improves the metric while *lowering* the original model's probability of its own output is the one that has actually moved the reading off the model's preferred answer. Copy this pairing.
- **Warning**: the corpus is filtered by the same metric used for evaluation, so this is a self-referential loop, and it is only as honest as the arm that keeps everything versus the arm that keeps the best.
- **Warning**: a cheap replacement is compared against the expensive thing it replaced, not against a like-for-like compute budget in any logged comparison — match decodes before claiming parity.

## Tags

unit: layer
form: replacement-model
method: other
eval: downstream-task
goal: control/editing
