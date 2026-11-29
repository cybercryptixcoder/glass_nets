# Neural Machine Translation of Rare Words with Subword Units

- **Key:** arxiv-1508.07909
- **Authors / organisation:** Rico Sennrich, Barry Haddow, Alexandra Birch; School of Informatics, University of Edinburgh
- **Date:** 2015-11 (v2 2015-11-27; v1 2015-08-31)
- **Link:** https://arxiv.org/abs/1508.07909
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

A neural translation model can only emit words it holds in its output vocabulary, so any word outside that list has nowhere to come from, and the usual workaround - hand the rare word to a separate dictionary or copying rule - assumes a one-to-one mapping between source and target words that often does not exist, and cannot produce a target word the model has never seen at all. The authors' question is whether the network can be made open-vocabulary from the inside, by feeding it pieces of words instead of whole words, on the intuition that names, compounds, cognates and morphologically built words are each produced by combining smaller units that are individually familiar. They count the intuition first, on their own data: among one hundred rare German tokens, most are compounds or names that could in principle be assembled from parts. The larger goal is an architecture where rare-word handling is not an external module bolted onto the decoder.

## What they studied

An encoder-decoder translation network with gated recurrent units over a bidirectional encoder and an additive attention model, at hidden size 1000 and embedding size 620. Unit of analysis: **the tokenisation that defines the input and output vocabulary** - the symbol sequence each word is cut into, and the size of the resulting vocabulary and corpus. WMT 2015 English-to-German (4.2 million pairs, roughly 100 million tokens) and English-to-Russian (2.6 million pairs, roughly 50 million tokens), evaluated on newstest2014 and newstest2015 with newstest2013 as development. Four segmentation families are compared: no segmentation, character n-grams (unigrams, bigrams, trigrams, optionally with an unsegmented shortlist of frequent words), and byte pair encoding, applied either per language or on a joint bilingual vocabulary.

## How they did it

Byte pair encoding is a compression routine that repeatedly merges the most frequent adjacent symbol pair into a new symbol; here the initial symbols are characters plus a special end-of-word marker, so the resulting merges are variable-length character n-grams and the only hyperparameter is how many merges to run. Two variants are tried: separate source and target encodings, and a single encoding learned over the joint vocabulary, which for Russian required transliterating the vocabulary to Latin script to learn the merges and then transliterating the merge list back to Cyrillic to apply it. Every system is trained with the same recipe - Adadelta, minibatch 80, a stage with a frozen embedding layer, gradient clipping at two different cut-offs, two independent runs each yielding eight saved models - and the headline single-system number is the best-on-development model out of those eight, with an eight-model ensemble reported beside it. The word-level baselines keep a large vocabulary and back off to a dictionary built with an external aligner for rare words; the subword arms drop the back-off entirely.

## What counts as an explanation here

An evaluation and a mechanism story, not an explanation of the network's internals. The object is a tokenisation scheme, justified by corpus statistics (tokens, types, unknown-token count) and by translation quality, plus a per-token measure of how well rare words actually come out. Nothing is inspected inside the model; the only claims about internal behaviour are inferences from output patterns, e.g. that the network learns transliteration and compounding from the pieces. It is not predictive about the network.

## How they judged success

BLEU (official WMT script) and chrF3, both reported as single-system and eight-model-ensemble on two test sets. The focused analysis is a frequency-stratified unigram F1 - clipped unigram precision and recall of target words, binned by training-set frequency rank and smoothed - read on the development set, plus a per-band precision and recall of out-of-vocabulary words, and a manual side-by-side of example sentences. Statistical significance is not computed anywhere; the authors themselves flag that on their development set two models can differ by up to 1 BLEU.

## What they found

Subword arms beat the word-level back-off baseline on both pairs. English-to-German single systems: the no-segmentation UNK-only baseline reaches 18.2 BLEU on newstest2014 and 20.6 on newstest2015, the dictionary back-off baseline 19.3 and 22.0, and the best subword arms 19.9 and 22.8 - the abstract's headline of 1.1 BLEU over the dictionary baseline. Ensembles reach 20.8 to 21.5 on 2014 and 24.5 to 25.3 on 2015, and one subword ensemble exceeds the syntax-based system by 0.9 BLEU on newstest2015. English-to-Russian shows a larger gap because the dictionary cannot transliterate: the back-off baseline sits at 21.7 and 19.1 against 23.7 and 20.4 for joint BPE, the abstract's 1.3 BLEU. The four subword families land within a fraction of a point of one another, which the authors read as the network being robust to the choice of unit. The frequency-stratified analysis is the part that carries the argument: unigram F1 falls with frequency for every system, the dictionary baseline has a visible recovery spike on out-of-vocabulary words because most of them are copyable names, and between rank 50,000 and 500,000 the system that represents that whole band as single words degrades heavily until it switches to subword representation, while the system that represents the band as subwords stays flat. Between rank 50,000 and 500,000 the dictionary baseline reaches 34% F1 against 38% for joint BPE, and above 500,000 it reaches 13.5% against 35%. A joint encoding also fixed transliteration consistency that independent encodings broke - the worked example is a Russian name segmented differently on the two sides, producing a spurious insertion and a deleted character.

## Limits and open problems they name

The vocabulary sizes are described as somewhat arbitrary and chosen mainly for comparability with prior work, with learning the right size for a task named as future work. The vocabulary-vs-length trade-off is a trade-off, not an optimum: character unigrams multiply the sequence length by more than five, which costs attention time. The combined encoding needs transliteration machinery that a general pipeline might not want. The BPE-60k arm shows that inconsistent segmentations across the two languages teach wrong transliteration rules. Segmentation that does not match morpheme boundaries still works but is described as less alignable. Model-to-model variance is explicitly left open, and they note that BLEU and chrF3 rank systems differently, which is why both are printed.

## What we take from it

**The unit defines what the network can express, and it is chosen before any training happens - so it is a free experimental variable, and this paper varies it while holding everything else fixed.** That is the same move the folder's probes need: when we claim a read-out fails on rare inputs, the first question is whether our unit is the thing that is rare. Mechanical rule: **any accuracy number our white-box model reports is stratified by the frequency of the unit it reads, and the entry prints the band counts (what fraction of tokens fall in each band) beside the per-band accuracy** - this paper does it with 92.8%, 4.7%, 0.8% and 1.7% and it is the single most useful paragraph in it. Second: the F1 curve has an upward spike at the rare end for the baseline, caused by copying names, and that spike is exactly the shape of a probe scoring well because the easy subpopulation is over-represented there - the fix is to print precision and recall separately, as this paper does, because the recall and precision numbers tell opposite stories about which system is losing what. Third, as a warning about reporting: the headline BLEU gain of 0.8 points sits beside an F1 change from 13.5% to 35%, and the authors say so explicitly rather than letting the headline stand alone.

## Tags

unit: layer
form: probe
method: decomposition
eval: benchmark
goal: understanding
