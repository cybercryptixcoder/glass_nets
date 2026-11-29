# Neural Text DeGeneration with Unlikelihood Training

- **Key:** arxiv-1908.04319
- **Authors / organisation:** Sean Welleck and Ilia Kulikov (New York University) with Stephen Roller, Emily Dinan and Jason Weston (Facebook AI Research), Kyunghyun Cho (NYU; CIFAR Azrieli Global Scholar); New York University and Facebook AI Research
- **Date:** 2019-09 (v2 2019-09-26; arXiv cs.LG)
- **Link:** https://arxiv.org/abs/1908.04319
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Likelihood training produces models whose generations are dull and repetitive. The field's fixes at the time were all decoding-time patches - top-k sampling, nucleus sampling, n-gram beam blocking - and the authors argue these accept the premise that the model's own next-token distribution is fine and only the picker is wrong. They want to show the model's probabilities are themselves wrong, and that the objective is a primary cause rather than the architecture or the human distribution. Their proposal adds a second term that pushes probability *down* on tokens the model would otherwise over-assign, keeping the likelihood term as the anchor. The larger goal is a model that decodes well under plain beam search, not just under samplers tuned to hide its flaws.

## What they studied
A 16-layer Transformer language model (8 heads, embedding 1024, feedforward 4096), word-level, trained on Wikitext-103; plus a GPT-2 medium fine-tuning arm (BPE-level). The unit of analysis is **the next-token probability vector at each position** - the softmax output, analysed through its gradient and through four summary statistics computed over it. No hidden state, head, layer or internal feature is inspected anywhere in the paper.

## How they did it
Three training objectives are compared. Maximum likelihood (MLE) as the baseline. Token-level unlikelihood: at each step, every other token already in the preceding context is a *negative candidate*, and the loss adds ``-alpha * sum log(1 - p(c))`` beside the ordinary log-likelihood (alpha = 1.0 in the reported runs unless swept). Sequence-level unlikelihood: starting from a saved checkpoint, they greedily decode continuations of training prefixes (length 50, continuation 100), mark the single token at each step that sits inside a repeating n-gram as the negative candidate, and fine-tune for 1,500 updates mixing that loss half the time with the token-level loss the model came from. That yields two more arms, sequence-only fine-tuning of an MLE model, and sequence fine-tuning of the token-level model. Evaluation completes validation and test prefixes with greedy search, beam search (width 10), top-k (3, 50) and nucleus (0.3, 0.9), then scores the outputs on repetition, vocabulary spread, perplexity and accuracy, and finally runs a pairwise crowdworker and expert preference study.

## What counts as an explanation here
Not a mechanism. The explanation is **arithmetic on the objective plus its gradient**: with one negative candidate the gradient with respect to the logits is the likelihood gradient with a per-token multiplier, `(1+alpha)` on the negative candidate and `(1 - alpha*p_neg/(1-p_neg))` everywhere else. From that they read a property of the optimum - as the negative candidate's probability rises, the gradient pushes *every other* token up, so an unlikelihood step is really a redistribution away from one token, not a suppression of it alone. The account is of why the objective is under-constrained, not of what the network computes.

## How they judged success
Token-level: `rep/l`, the fraction of top-1 predictions that appear in the previous l tokens, and `wrep/l` which counts only repeats that are also wrong; `uniq`, the number of distinct greedy predictions over a held-out set. Sequence-level: `seq-rep-n`, the duplicate n-gram fraction of a 100-token continuation, and `uniq-seq`, the distinct tokens those continuations contain. Quality: test perplexity and next-token accuracy. Human: pairwise "which continuation is more natural", two-sided binomial test at p < .05, with three crowdworker quality-control mechanisms and a separate small expert panel. Human references are the same metrics computed on real Wikitext-103 text.

## What they found
The MLE baseline reaches 25.64 test perplexity yet generates 4-grams that are repeats 0.442 of the time against 0.006 for human text, uses 10.8k distinct tokens in continuations against 19.8k for humans, and predicts a token from the preceding 128 words 62% of the time where ground-truth text does so 49%. Token-level unlikelihood cuts seq-rep-4 to 0.283 under greedy decoding at a small perplexity cost (26.91) and roughly the same accuracy. Sequence-level fine-tuning drives it far lower: 0.013 under beam search, with 19.1k unique continuation tokens, and 25.42 perplexity for the sequence-only arm. After sequence fine-tuning beam search beats greedy, which is the reverse of the baseline ordering. Fine-tuning a GPT-2 medium with the sequence loss moves seq-rep-4 from 0.460 to 0.042 at a small perplexity cost (15.82 to 18.49). Human preference: the combined model wins 82% against the MLE baseline, 75% against the token-only model, 59% against the baseline with nucleus sampling, 60% against beam blocking; experts give 83% and 74% on the last two. The reference text still beats the combined model 64% of the time.

## Limits and open problems they name
They do not settle the cause of degeneration - architecture and, more interestingly, whether the human distribution itself has a repetition structure a fixed-corpus objective cannot represent remain possibilities they say they have not ruled out. Sequence fine-tuning needs decoding, so sample efficiency and update count are constraints they acknowledge. Penalising a random 10% of generated tokens also helps (Appendix D), which weakens any claim that the *repetition-specific* candidate rule is the operative ingredient; and penalising 90% helps beam search but not greedy, which they leave as open. Their own numbers show the reference text is still preferred over their best model, so the degeneration is reduced rather than removed.

## What we take from it
A **measure and a framing**. First, `rep/l` and `wrep/l` are cheap, model-agnostic, and computed from the top-1 argmax alone - they need no sampling, no judge and no labels beyond a held-out corpus, which makes them the right small instrument for checking a white-box model's predicted behaviour against a black-box model's actual behaviour under our own interventions. Second, their evaluation design is the one this survey keeps asking for elsewhere: automatic metrics, human preference and a *reference-human* row in the same table, so "improved" has a ceiling and a floor. Third, the gradient multiplier is a warning worth carrying: a loss term that lowers one probability lowers it by inflating everything else, so an objective stated as "suppress X" is arithmetically "raise not-X" - and any of our steering or editing claims that read as suppression should be checked for the same induced redistribution. Fourth, the ablation that matters is the one they nearly buried - random-token candidates capture much of the effect - and reading it beside the CRINGE entry already in this folder (a successor that swaps the candidate rule) is the cheapest test of whether the mechanism is the candidates or the second term.

## Tags
unit: whole-model
form: description
method: training-interpretable
eval: human-rating | downstream-task | benchmark
goal: understanding | evaluation-of-methods
