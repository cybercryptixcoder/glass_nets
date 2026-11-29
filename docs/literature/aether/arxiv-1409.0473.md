# Neural Machine Translation by Jointly Learning to Align and Translate

- **Key:** arxiv-1409.0473
- **Authors / organisation:** Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio; Jacobs University Bremen, Germany; Université de Montréal
- **Date:** 2014-09 (v1 2014-09-01; v2 2014-09-04)
- **Link:** https://arxiv.org/abs/1409.0473
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

The encoder-decoder translation network of the previous year compresses an entire source sentence into one fixed-length vector before the decoder starts emitting, and an earlier study by the same group showed this breaks down as source sentences get longer - the network is being asked to hold a whole sentence's worth of information in a single vector regardless of how much there is. The authors want a translation model that never has to do that: one that keeps the whole encoded input available and, at every output step, picks the part of it that is relevant to the word it is about to emit. They frame this as teaching the model to search the source while it translates, instead of reading it once and remembering. The larger goal is a single jointly trained network whose internal routing can be inspected - the routing being the thing they end up showing pictures of. This is the paper the folder's entire attention-and-alignment thread is built on, and it had been cited unread by four consecutive entries before this one.

## What they studied

An English-to-French translation system over ACL WMT 2014 (a 348-million-word subset after data selection, per-language shortlist of 30,000 words, 3,003 test sentences). Unit of analysis: **the per-step weight vector over source positions** (the authors call them annotations) that the decoder computes before every output word, and the annotation sequence the encoder produces. Two architecures are compared at matched size: the plain encoder-decoder (one 1000-unit gated encoder, one 1000-unit decoder) and the proposed model (bidirectional encoder of 1000+1000 units, 1000-unit decoder), each trained twice - once on sentence pairs up to 30 words, once up to 50 - so the comparison is four systems plus a longer-trained arm and a phrase-based baseline. Hidden size 1000, embeddings 620, maxout output layer of width 500 throughout.

## How they did it

The encoder runs a forward and a backward gated recurrent network over the source and concatenates the two states at each position, so every source word carries a summary of both what precedes it and what follows. The decoder is the same gated recurrent unit as in the baseline, with two changes: its state is a function of the previous state, the previous output word, and a context vector; and that context vector is recomputed at every step as a weighted sum of all encoder annotations, with the weights a softmax over scores from a small feed-forward network that reads the previous decoder state and one annotation. The scoring network is trained with everything else by backpropagation through the softmax - alignment is deliberately not a latent variable to be marginalised, which is the design choice the paper defends hardest. A vocabulary for the phrase-based baseline's comparison is not used at all; the baseline has the same training data and the same procedure, differing only in having no alignment. Decoding is beam search. Models are trained with Adadelta, minibatch 80, for about five days each, with orthogonal initialisation of the recurrent matrices, gradient-norm clipping at 1, and length-sorted minibatches rebuilt every twenty updates.

## What counts as an explanation here

A **soft alignment**: for each output word, a probability distribution over source positions, printed as a greyscale matrix. It is explicitly partial - the authors say the weight "reflects the importance" of a source position rather than asserting it is a linguistic alignment - and it is descriptive, not predictive of the model's behaviour on unseen sentences. The alignment is read off the trained network rather than probed for, and the argument that it is meaningful rests on four pictures plus the observation that the same weights were used to produce the translation being plotted. No feature, direction or circuit is proposed.

## How they judged success

BLEU on newstest2014, reported on two populations: all sentences, and only sentences whose source and reference contain no out-of-vocabulary word (in the latter the models are forbidden to emit the unknown token). Length-stratified BLEU curves as a secondary view. Training and development negative log-likelihood per system as a diagnostics table. Qualitative evidence: four alignment matrices chosen as one arbitrary sentence plus three random 10-to-20-word sentences without unknown words, and two long test sentences translated side by side with the baseline and with the reference translation. No significance testing, no confidence interval, no seed variation, and no human evaluation - the strongest claim of parity with the phrase-based system is made only on the no-unknown-word population.

## What they found

The aligned model beats the plain encoder-decoder on every cell. On all test sentences it reaches 21.50 and 26.75 BLEU at the two length cutoffs against 13.93 and 17.82, and on the no-unknown-word population 31.44 and 34.16 against 24.19 and 26.71; the 30-word arm under the new architecture already outperforms the 50-word arm of the old one, which the authors read as the architecture, not the training-sentence length, carrying the gain. The longer-trained arm reaches 28.45 and 36.15, against 33.30 and 35.63 for the phrase-based baseline - so the alignment model passes the classical system on the clean population and still trails it on the full population. On the length curve the baseline degrades steadily with sentence length while both aligned arms stay roughly flat, with the 50-word arm showing no deterioration even beyond 50 words; the two long-sentence examples support this, with the baseline drifting off the source meaning at roughly the thirty-word mark and the aligned model staying faithful. The alignment matrices are largely diagonal (English-French reordering is mostly local) with the informative exceptions being exactly where the two languages differ: a phrase that reverses internally is handled by a jump followed by backward steps, and a source article is resolved by looking at the following noun rather than being mapped to a single target token.

## Limits and open problems they name

The weight computation is quadratic in sentence length - every source position is scored for every output position - which the authors accept because they work with 15-40-word sentences but say could limit the method elsewhere. Rare and unknown words are named as the open problem, in one sentence in the conclusion. The attention is unconstrained and could in principle attend anywhere, which is stated as a virtue (reordering) rather than investigated. Training cost is five days per model on a single GPU per arm and the longer arm took 252 hours. The comparison to the phrase-based system is not compute- or data-matched - the classical system also used a separate 418-million-word monolingual corpus - which the authors state, acknowledging the neural side used parallel data only.

## What we take from it

**This is the folder's cleanest case of a quantity that is both the object being explained and an artefact of the computation, printed without the control that would separate the two** - and that matters for us because the same weight tensor will be our probe target on every architecture downstream of this one. The weight vector is a softmax, so it sums to one by construction; every matrix that looks convincingly diagonal does so partly because a peaked softmax is the default, and the paper never runs a version where the scores are replaced by constants or by a random projection to show the diagonal is earned. Read beside the folder's rule about distractor arms (an absolute score cannot show the input was used; only a wrong-input comparison can), the mechanism rule here is: **any attention map or routing weight we report ships a null map on the same sentence from the same architecture with the routing inputs permuted or mock-scored, because a softmax over positions is diagonal-ish under many input-independent score functions too.** Second, the ranking of the four BLEU cells is the paper's whole quantitative case and every comparison is between architectures that differ in **two** ways at once - the aligned model also has a bidirectional encoder, so "alignment helps" and "reading the sentence both ways helps" are not separated anywhere, and the no-alignment baseline is not given a bidirectional encoder of its own. Third, the honest-population move is worth reusing exactly as printed: the headline parity with the phrase-based system is stated for the no-unknown-word population and the full set is printed beside it, 26.75 against 33.30, which is the same denominator discipline the folder's most recent entry took from subword units. Fourth, a framing worth stealing: alignment is designed as a differentiable quantity on purpose, so the cost function's gradient reaches it - the authors say they chose this over treating alignment as a hidden variable precisely so it could be trained. For a white-box model this is the difference between an attribute we can fit and an attribute we can only infer.

## Tags

unit: layer
form: direction
method: decomposition
eval: prediction/simulation
goal: understanding
