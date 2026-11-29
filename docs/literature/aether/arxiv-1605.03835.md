# Noisy Parallel Approximate Decoding for Conditional Recurrent Language Model

- **Key:** arxiv-1605.03835
- **Authors / organisation:** Kyunghyun Cho; New York University
- **Date:** 2016-05 (v1 2016-05-12)
- **Link:** https://arxiv.org/abs/1605.03835
- **Kind:** paper
- **Read from:** full text (v1 HTML at https://arxiv.org/html/1605.03835v1, 169,665 raw chars, 122 math spans all read from alttext, stripping to 935 lines; v2 does not exist as HTML). Abstract, Sections 1-6 including Future Work, acknowledgements, complete references; no appendices beyond footnotes. Tables 1-4 read cell by cell against their headers. No figures in this version.
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The author notes that work on conditional recurrent language models had concentrated on
architectures, training objectives and applications, while the decoding step had been left at
greedy or beam search by default. The paper asks whether a better output can be obtained from an
unchanged network purely by changing how the network is *run* at generation time, and it proposes
a decoding schedule with a specific mechanistic story attached: the hidden-state manifold of a
trained network is stretched so that small moves in hidden space land on neighbouring plausible
configurations of the input space, and noise therefore lets a decoder hop between modes cheaply.
The larger goal is deployment economics - a decoding scheme that buys translation quality with
extra cores rather than extra latency. Written just before the diversity-decoding literature the
folder has been reading, it is the paper that this lineage cites as the origin of the idea of
perturbing the internal state instead of expanding a search frontier.

## What they studied

One attention-based English-to-Czech encoder-decoder: single-layer bidirectional GRU encoder and a
GRU decoder with additive attention, 1028 units chosen deliberately off a power of two (the paper's
own footnote says the odd size came from an earlier typo), 512-dimensional embeddings, BPE subword
symbols on both sides, about 12 million WMT'15 sentence pairs, trained for two and a half weeks,
early-stopped on newstest-2013 validation perplexity and tested on newstest-2014 with
newstest-2015 named but not reported in the body. The unit of analysis is **the decoded sequence**
and, one level down, **the hidden state of the decoder RNN at each transition**, which is where
the perturbation is applied. No head, layer, direction or feature is inspected; the "hidden space"
claim in the motivation is not measured anywhere in the paper.

## How they did it

The method is a meta-algorithm over any inner decoder. Eq. 5's recurrence is replaced by one in
which independent Gaussian noise is added to the previous hidden state before the transition
function, with a time-dependent standard deviation that starts at sigma-zero and anneals as the
reciprocal of the step index, so early tokens are explored hardest and the decode settles as
context accrues. M such noisy decodes are run in parallel with no communication until the end, and
the finished candidates are compared under the *unperturbed* model's log-probability, the best one
returned. One chain is run with zero noise so that the result can never be worse than the plain
inner decoder - the paper's stated quality guarantee. Experiments vary the initial noise over four
levels, the number of chains over three values, and the inner decoder over greedy and beams of
width five and ten. Baselines are greedy, beam search at the same two widths, stochastic sampling
at the output with the same three chain counts, and the diverse-decoding method of
arXiv:1601.00372 with its penalty weight searched over four values and beam width over two.
Selection of the best operating point is by validation average log-probability and, where stated,
validation BLEU. The main metric is the average negative log-probability the model assigns to its
own decoded output, with sentence BLEU as a secondary measure.

## What counts as an explanation here

An algorithmic account plus a geometric story. The decoding procedure is fully specified and
reproducible (noise distribution, annealing schedule, selection rule, guarantee). The mechanism -
that a nonlinear hidden layer linearises the data manifold so that hidden-space perturbations move
between modes without falling off it - is asserted from prior work and used as motivation, then
tested only indirectly by one contrast: perturbing the hidden state versus sampling at the output.
There is no probe, no direction, no measurement of the manifold claim itself, and no prediction
about what the network will do beyond the procedure's expected effect. Partial explanation of a
computational choice, not of the network.

## How they judged success

Average negative log-probability of decoded sentences (lower is better) on validation and test,
sentence BLEU (higher is better) on the same two sets, read off four tables. Comparisons: NPAD versus
greedy versus stochastic sampling at matched 50 chains; NPAD chain counts 5, 10, 50; NPAD stacked on
beams of 5 and 10; NPAD versus diverse decoding at matched beam width with each method's own
hyperparameter selected on validation. The headline "closes the greedy-to-beam gap" comparison is
stated as a pair of differences (7.9617 versus 0.7789 in negative log-likelihood, 1.66 versus 0.43 in
BLEU between greedy and beam width 10 with and without the outer loop). No statistical test, no
seed, no repeat, no interval anywhere.

## What they found

Noise helps, and the annealing operating point chosen (0.3 on validation) is the best of the four
levels tried on validation, with test noise 0.5 giving the top test BLEU (18.13) even though its
validation score was worse than 0.3's. Against greedy at 50 chains, NPAD improves NLL from 27.879 to
20.4463 and BLEU from 15.5 to 16.71 on validation (test BLEU 16.66 to 18.03). Stochastic sampling at
the same 50 chains improves much less on validation NLL (22.9818) and BLEU (15.64), which the author
reads as the direct evidence that hidden-state perturbation beats output-space perturbation. More
chains monotone-help: 21.5984 / 21.054 / 20.4463 validation NLL at 5 / 10 / 50. Stacked on beam
search the gains are small (beam 5: NLL 20.1842 to 19.8106, BLEU 17.03 to 17.19; beam 10 test NLL
22.4392 to 21.9786, BLEU 18.59 to 18.78), and the paper's stated point is that adding the outer loop
makes the gap between cheap and expensive inner decoders collapse - which means that most of what
beam search was buying is recoverable by parallelism rather than by search. Diverse decoding,
reimplemented here without the reranker its authors used, gives essentially nothing (validation NLL
20.1859 at beam 5 against beam's own 20.1842, test 22.8156 against 22.8106), and the paper names the
missing reranker as the likely reason.

## Limits and open problems they name

The author lists three: noise injected during *training* and its interaction with noise at decoding
is unstudied; only white Gaussian noise with reciprocal annealing is tried, other noise shapes and
schedules are open; and the method is validated only on translation, not on captioning, speech or
other sequence tasks. Beyond those, the paper's own framing concedes cost: the method is M times
more expensive in total computation and is defended on wall-clock grounds under a distributed
assumption, with the latency claim tied to the 2-plus-epsilon constant. One model, one language pair,
one training run, one test set reported, and every table cell is a single decode pass.

## What we take from it

- **A measure**: the negative log-probability the model assigns to its own output, reported beside
  the task metric. This is the folder's cleanest case of an internal quantity being the *primary*
  eval - the number that ranks arms in most tables is the model's own likelihood of its own text,
  and BLEU is secondary. It is also the number the selection rule optimises, so it is not an
  independent measure (see the warning below).
- **A method**: run many noisy samples of a deterministic procedure and keep the best by the
  unperturbed score. Cheap to implement and it makes the "one chain at zero noise" guarantee free.
- **A framing**: perturbing an internal representation is a different and better-behaved search
  space than perturbing the output. Directly usable for our probing setups, where the natural
  analogue is perturbing a probe's read-out rather than resampling the input.
- **A warning (the sharp one)**: two of the arms in Table 1 are compared on a metric that one of
  them is defined to optimise. NPAD's selection rule is argmax of the same log-probability that the
  NLL column reports, so the NLL gain is partly arithmetic, not evidence. The BLEU column is the
  honest one, and there the two arms are much closer. Any probe or reranker whose selection
  criterion is also its reported metric ships a second, criterion-independent metric or the entry
  says the number is tautological.
- **A warning (the pipeline one)**: the diverse-decoding row that "does nothing" is the method
  without its reranker, exactly the component run 1046's candidate-set rule predicted would be
  missing. This paper is therefore the folder's best documentation that the same method has
  different value depending on a component the reimplementer dropped. A negative replication ships
  the pipeline diff, not just the number.
- **A pattern line**: an intervention that searches over a hidden state and selects by model
  likelihood reports the likelihood-based metric and an external metric separately, because the
  first is the criterion and the second is the measurement.

## Tags

unit: whole-model | layer
form: program | steering
method: other (inference-time perturbation of the recurrent hidden state)
eval: downstream-task | benchmark
goal: understanding | evaluation-of-methods
