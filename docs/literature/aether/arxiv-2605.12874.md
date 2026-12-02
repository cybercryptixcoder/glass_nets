# Descriptive Collision in Sparse Autoencoder Auto-Interpretability: When One Explanation Describes Many Features

- **Key:** arxiv-2605.12874
- **Authors / organisation:** Jordan F. McCann (independent researcher)
- **Date:** 2026-05-13
- **Link:** https://arxiv.org/abs/2605.12874
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Automated interpretability labels SAE features with one short natural-language sentence, and the standard way to check those labels is to ask whether the sentence predicts when the feature fires. The author argues this test answers the wrong question. Every critique in the field so far takes a feature as given and asks whether its explanation is adequate; the complementary question — whether the explanation distinguishes this feature from the thousands of others that could carry the same sentence — is never asked, and cannot be answered by the current scoring family. The paper names this failure descriptive collision, shows it is pervasive in the largest public human-annotated SAE corpus, proves that detection-style scoring is blind to it by construction, and proposes two scorers that are not. The larger stake is the one this survey keeps circling: a label is a referent in downstream claims ("the model uses **the** plural-noun feature"), and if a hundred features carry that label the claim is a hundred times weaker than it reads.

## What they studied

722 human-annotated SAE features — 470 from Gemma 2 2B SAEs and 277 from Pythia 70M SAEs, one duplicate dropped — from the corpus released with the Sparse Feature Circuits work. Each feature carries a short expert-written annotation plus an optional free-text note. The unit of analysis is the **annotation string** rather than the feature: the paper's object is the map from a dictionary of features to a much smaller space of English noun phrases, and the population statistics of that map. No SAEs are trained and no machine-generated labels are collected; the human labels are used as a low-noise proxy for what an auto-interp pipeline would emit, with the argument that machine labels should collide at least as badly.

## How they did it

The empirical work is a reanalysis of a public annotation file. Each annotation string is grouped into a collision cluster — all features whose label is byte-identical to it — and the paper reports the cluster-size distribution, the layers and components each large cluster spans, the annotation word length, and the fraction of author notes that hedge. Two information-theoretic quantities are computed over the whole corpus: the mutual information between feature identity and annotation string, and the residual conditional entropy of feature identity given the annotation. A short proposition is proved about detection scoring, and two alternative scorers are defined with pseudocode and a stated judge-call cost. The discrimination scorer builds, for each feature, a set of k activation-similar neighbours by Jaccard overlap of binarised activations on a reference corpus, then asks a judge which of two texts a feature's sentence describes better — one text where the feature fires and the neighbour does not, one where the neighbour fires alone — and averages the win rate, which is an LLM-judge analogue of a pairwise AUC. Nothing is run: the paper is a measurement of a corpus plus a design proposal, and it says so.

## What counts as an explanation here

A single short English string per feature, exactly as current pipelines produce. The paper's contribution to the form is a **demand on it** rather than a new kind: an explanation must be *discriminating*, not merely *adequate*. Identity of a feature is treated as an information-theoretic quantity — how many bits about which feature you have after reading its label — so the explanation object is scored by its power to single out a referent from the population. Partial by design: the paper never claims a sentence could fully identify a feature, only that the current scoring cannot tell whether it does at all.

## How they judged success

Three measures, none of them requiring training. (1) Collision statistics: unique strings vs features, mean/median/max cluster size, fraction of features in clusters of size at least two and at least ten, cumulative coverage of the largest clusters, layer-span and component-span per cluster, annotation length, and the hedge rate in notes. (2) Descriptive resolution: mutual information between feature identity and label, with `log2 N` as its ceiling and the residual ambiguity reported as an effective alphabet size. (3) A structural argument: a proposition that any score depending only on the explanation and the feature's activation indicator returns the same value for every feature in a cluster. Corrective scorers are proposed with cost per feature in judge calls, but neither is empirically validated against a human baseline.

## What they found

Of 722 annotated features only 235 distinct strings appear. The mean cluster size is 3.07, the median is 1, but the largest is 101: the string "plural nouns" labels 101 distinct features — about 14 percent of the corpus — spanning 18 layers of two different models and four components (residual stream, MLP, attention output and token embedding), and its members' own notes variously qualify it as algebra contexts, scientific contexts, coding contexts, any syntactic position, or as predicting specific token forms. 82.1 percent of features (593) sit in a cluster of size at least two and 40.3 percent (291) in one of size at least ten. Description resolves 6.65 of the 9.50 available bits (70.0 percent), leaving 2.85 bits of residual entropy, i.e. about 7.2 effective candidates after reading the label; Gemma resolves 61.8 percent and Pythia 80.9 percent. 106 strings are used more than once and 60 of those (56.6 percent) span at least two distinct layers, which the author notes cannot be one feature in any sense since an SAE feature is layer-local. Annotations average 2.98 words and 73.0 percent are three words or fewer. Of the 70 features with an author note, 39 (55.7 percent) use hedging language. The ten most-common strings cover 38.9 percent of features and the top twenty 50.1 percent. Collision-adjusted detection — dividing the detection score by cluster size — would cut the apparent quality of "plural nouns" by a factor of 101 at no extra judge cost.

## Limits and open problems they name

One corpus, one annotator's conventions, and every magnitude is corpus-specific — the author is explicit that only the qualitative phenomenon is meant to generalise. Machine-generated labels are never measured; the claim that they collide more badly than expert human labels is an argument from the narrower descriptive register, not a result, and the author says validating it needs judge access they did not have. Discrimination scoring depends on how the neighbour set is chosen, and the conjecture that rankings are stable across Jaccard, embedding-similarity and decoder-cosine neighbour definitions is untested. Some collision may be *informative* — the same concept genuinely represented at several depths as part of a routing or refinement circuit — and separating benign from pernicious collision is left open. The paper runs no judge at all: neither corrective scorer has an empirical score beside it.

## What we take from it

A **measure** and a **warning**, both cheap. The measure: report, beside every label-based interpretability number, the size of the label's collision cluster and the mutual information the label space carries about feature identity, because a label quality score and a label *resolution* score are different quantities and only the second one is about referents. The information-theoretic form is the reusable half — treating how much of the dictionary a label can distinguish as bits and computing the ceiling from the dictionary size turns "the labels are too vague" into an arithmetic statement with a denominator. The warning: this is the same structural trap this loop has recorded three times already in other clothing — a metric whose target space is smaller than the space it scores will be satisfied by generic answers (untrained dictionaries outscoring trained ones, KL objectives collapsing a ranking, CKNNA rising for a random projection). Here the target space is English rather than a scalar, and the consequence is that the label is a plausible *description* that is not an *identifier*. For our predictive model this matters directly: if we condition predictions on a named concept, the collision cluster is the size of the error bar on that name, and downstream claims of the form "the model does X with the [label] feature" should be read as ranging over the cluster.

## Tags
unit: feature
form: description | dictionary
method: SAE | other
eval: benchmark | faithfulness
goal: evaluation-of-methods | safety/auditing
