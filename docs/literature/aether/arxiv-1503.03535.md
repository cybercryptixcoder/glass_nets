# On Using Monolingual Corpora in Neural Machine Translation

- **Key:** arxiv-1503.03535
- **Authors / organisation:** Caglar Gulcehre, Orhan Firat, Kelvin Xu, Kyunghyun Cho, Loïc Barrault, Huei-Chi Lin, Fethi Bougares, Holger Schwenk, Yoshua Bengio; Université de Montréal, Middle East Technical University, Université du Maine (a footnote records the Firat line as work done while at Montréal; the first two authors are marked equal-contribution)
- **Date:** 2015-06 (v2 2015-06-12)
- **Link:** https://arxiv.org/abs/1503.03535
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
End-to-end neural translation systems were competitive on pairs with large sentence-aligned corpora, but the field's whole supply of training signal came from parallel text. Monolingual text in the target language is abundant for almost every language and every domain; it simply lacks the alignment. The authors ask whether a separately trained recurrent language model, trained on far more monolingual text than the translation pair provides, can be wired into a translation network and make it better. The step matters for the general question of composing separately trained networks, since it asks what a second network's internal state reports to the first and whether the first can learn to use or ignore it.

## What they studied
Four translation directions: Chinese-English (broadcast-conversation domains, plus newsgroup text), Turkish-English (TED talks, low resource), and the two high-resource WMT'15 pairs Czech-English and German-English. Unit of analysis: the decoder's hidden state at each output step, the language model's hidden state at the same step, and a scalar gate computed from the language model's state. The alignment weights between source and target are used only for a rare-word copying heuristic. No probe, direction or feature analysis is performed anywhere.

## How they did it
A baseline attention-based encoder-decoder is trained on parallel data; a separate recurrent language model (LSTM-based, trained on English Gigaword) is trained on monolingual data with its own vocabulary. Two compositions are compared. In shallow fusion the decoder searches as usual, and each candidate's next-word score is the translation score plus a fixed weight times the language-model score, with the weight tuned on development data. In deep fusion the two hidden states are concatenated and fed into the output layer, and only the output layer's parameters are finetuned afterwards, deliberately leaving the language model's own recurrent parameters untouched so its monolingual knowledge is not overwritten. Deep fusion adds a gate: a logistic function of the language model's hidden state, multiplied into that state before the output layer, whose bias is initialised negative so the gate starts near one quarter on average and must learn to open. Vocabulary, segmenter, beam width and rare-word handling differ across pairs and are reported per task; development-set BLEU drives early stopping and the fusion weight.

## What counts as an explanation here
There is no explanation of the network in the interpretability sense. The nearest thing is the gate: a single learned scalar per output step, offered as evidence about *when* the second network's contribution is wanted. The authors read the gate's average and spread across development sets as a measure of how far the monolingual corpus matches the target domain. It is a behavioural description of one mixing coefficient, not a claim about what either network represents, and it predicts no individual translation.

## How they judged success
BLEU on defined development and test sets for all four pairs, against a same-recipe translation baseline, against shallow fusion, and for Chinese-English also against phrase-based and hierarchical phrase-based systems with and without a neural language-model rescorer. Turkish-English is compared against previously published best single-system and combination results. A development-set perplexity column for each language model is printed beside the gate statistics and is used to explain the size of each gain.

## What they found
Deep fusion beats the translation baseline on every pair, and the margin tracks domain match rather than data volume. On Turkish-English the development score rises from 14.50 to 15.69, and test-set gains run to about a point and a bit, with a headline claim of up to 1.96 points over the previous best on the separate test sets; on Chinese-English the improvement is marginal and the conversational-speech test cell actually falls slightly (23.59 to 23.50). On the high-resource pairs the gains are small and ordered the same way (German-English 23.61 to 24.00, Czech-English 21.89 to 22.36). Coloring the table is the perplexity column: the language model scores 223.68 on the Chinese development set and 78.20 on both European pairs, and the gate's average opening runs 0.23 and 0.12 on the pairs that improved little (with spreads near zero on Chinese) against 0.28 and 0.31 on the pairs that improved most. Shallow fusion helps on every pair but by less, and it is the arm that is nearly flat where the domains disagree.

## Limits and open problems they name
The authors conclude that the size of the benefit depends heavily on how close the monolingual corpus is to the target domain, and propose language-model domain adaptation as future work. They do not offer a mechanism for the gate beyond the domain argument, and they do not attempt to say what the two hidden states separately contribute to the concatenated output.

## What we take from it
The reusable object is the **gate as a learned, inspectable mixing coefficient between two networks**, and the discipline around it: a second frozen network is attached through a weighted input whose weight is itself a function of that network's state, and the entry then reports both the weight's average and the second network's standalone quality. The two columns together are what turn "the extra network helped little" into "the extra network had little to say here". The warning is the converse of the paper's headline: **a mix-in whose quality is measured on its own corpus cannot be validated by its own score**, and here the one pair where the language model is weakest in perplexity is also the one where fusion is closest to noise, which is the checkable pattern but is never tested causally (no arm matches perplexities across pairs). Methodologically worth copying: finetuning only the output layer, because it keeps the second network's parameters available for inspection after composition; and the printed gate spread, which exposes that a low average can mean "consistently closed" (Chinese, spread 0.0009) or "open sometimes" (Turkish, spread 0.02).

## Tags
unit: layer
form: steering
method: other
eval: downstream-task | benchmark
goal: control/editing
