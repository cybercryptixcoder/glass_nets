# shapiq: Shapley Interactions for Machine Learning

- **Key:** arxiv-2410.01649
- **Authors / organisation:** Maximilian Muschalik, Hubert Baniecki, Fabian Fumagalli, Patrick Kolpaczki, Barbara Hammer, Eyke Hüllermeier; LMU Munich / Munich Center for Machine Learning, University of Warsaw / Warsaw University of Technology, Bielefeld University CITEC, Paderborn University
- **Date:** 2024-10-02 (NeurIPS 2024 Datasets and Benchmarks track)
- **Link:** https://arxiv.org/abs/2410.01649
- **Kind:** tool (library plus benchmark suite, with an empirical evaluation)
- **Read from:** full text (HTML build of Sections 1-3 and the PDF for Sections 4-5 and Appendices A-E)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Shapley values are the field's default way to split a prediction among input features, but they say nothing about
features that only matter together. The authors' motivating image is a latitude/longitude pair: each contributes
something alone, and only their joint reading encodes an exact location. Game theory already has the object for this
- an interaction, the value of a group as distinct from the sum of its members - but the algorithms that estimate
interactions were scattered across papers, implemented per-application, and each one requires real mathematical
care to reimplement. The larger goal is to make interaction-level explanation a normal research object: one library,
one interface, every current estimator, and a shared benchmark so that a new estimator can be compared without the
author of the comparison building the ground truth themselves.

## What they studied
Entities (players) rather than neurons. The players are whatever the chosen game treats as players: input features,
data points, data subsets, weak learners in an ensemble, clusters, or words and image patches when the model is a
language model or a vision transformer. The models behind the games are scikit-learn decision trees, random forests
and k-nearest-neighbour/logistic models, XGBoost gradient-boosted trees, small PyTorch networks, a ResNet-18, a
vision transformer, and a small transformer language model for sentiment. Five public datasets back the games:
AdultCensus (14 features), BikeSharing (12), CaliforniaHousing (8), a sentence-filtered subset of IMDB where each
input is at most 14 words, and ImageNet test images.

## How they did it
(1) They define a cooperative game for each application: a value function over every coalition, i.e. every subset of
players, with the worth of the empty coalition fixed. For local and global explanation the worth of a coalition is
the model evaluated with the absent inputs filled in - marginal imputation, conditional imputation, a mask token for
the language and vision transformers, or the mean pixel value for the ResNet superpixels; for feature and ensemble
selection and for data valuation the worth is performance after retraining on the coalition's features, members or
points; for clustering it is a clustering quality score; for unsupervised feature importance it is total correlation;
for a synthetic "sum of unanimity" game it is a linear combination of random unanimity games with coefficients in
[-1, 1]. (2) They compute ground truth exactly wherever it is affordable: for games with at most 16 players they
enumerate all coalitions and store the game to disk, so every later experiment reads a file instead of making the
2^16 value calls again; beyond 16 players they rely on analytical solutions (tree distribution for tree models,
linear-time interaction computation for the synthetic games). (3) They assemble 100 game configurations across ten
domains from those five datasets - 2,042 pre-computed individual configurations in total - and split 50 of those
configurations into many random instances to get a distribution over games. (4) They run every estimator in the
library against those exact values at a ladder of evaluation budgets and score it by mean squared error and by
precision at five (the top five interactions recovered). (5) Separately, they score faithfulness of the different
interaction indices as a function of explanation order using a Shapley-weighted squared-error metric, on one
synthetic game with a single planted interaction of a chosen size and on four real applications.

## What counts as an explanation here
A vector of numbers - one per coalition up to a maximum size k - that is meant to add up to the game's total worth.
At k = 1 the vector is the ordinary Shapley values; at k = 2 it adds a number for each pair; at the highest k the
vector is the full Möbius representation, which reproduces every one of the 2^n game values exactly. The library
offers eighteen such indices, several of them not additive to the total, and their central argument is that the
order k is itself the explanation's resolution knob: too low and interactions are absorbed into single-feature
values, too high and the volume of numbers defeats the reader. Explanations are partial by construction at every k
below the maximum, and every one of them is defined relative to an explicitly chosen game, including the imputation
rule for absent inputs. Explanations are for prediction only in the exact sense that a high-order vector can be
re-scored into a fitted value for any coalition and compared to the game - nothing here predicts what happens to the
model under an intervention.

## How they judged success
Two families. For approximation: mean squared error between the estimated and the exact interaction vector, and
precision at five (does the estimator find the five largest interactions), both plotted as functions of the number of
model evaluations spent relative to the full 2^n budget; the headline comparison is a per-application tally of how
often each estimator produced the best score, for the single-feature (Shapley) and the interaction (2-SII) settings
side by side. For the faithfulness claim: a Shapley-weighted squared error between the true coalition worths and the
worths reconstructed from the truncated index, reported as a weighted R-squared as a function of explanation order,
with the Shapley value itself as the order-one reference printed on each panel. Their controls are the exact values
- not human judgements - and the ten independent game instances per configuration supply the spread.

## What they found
On the faithfulness side, pairwise interactions already recover far more than the Shapley value: on the four
real applications the order-one weighted R-squared values printed on the panels are 0.66 for local explanation with
conditional imputation, 0.36 for local explanation with a chat-style imputer, -1.62 for global explanation, and -0.08
for dataset valuation, and every one of them rises as the order increases. The synthetic panels show the cost of
ignoring structure: with a single planted interaction the order-one score falls as the planted group grows, from 0.11
at size four to -0.1, -0.28 and -0.57 at sizes five, six and eight, so a large interaction makes the Shapley
decomposition actively misleading. The authors' own recommendation is the pairwise case as the safe default, with the
faithfulness-optimised index reserved for when the metric itself is the target. On approximation, the sharpest result
is that there is no single winner: rankings swing by application, with the regression-based estimators strongest where
a coalition's size does not systematically change its worth, and the stratified samplers strongest where it does
(dataset and data valuation, ensemble selection). Their explanation for the split is checked against the games' own
Möbius decompositions, which are visibly of lower order for local explanation and higher for data valuation, and the
regression-based estimators degrade when the higher orders dominate.

## Limits and open problems they name
The tree-model estimator is written in Python but needs no model inference at all, so a compiled implementation is
the obvious speed-up and is not done. Choosing the wrong index for an application can produce genuinely misleading
explanations, and the paper points at the index-selection problem repeatedly without solving it. Every result here is
on tabular data plus small vision and language examples: the games are all at or below roughly fifteen players except
where an analytical ground truth exists, so nothing is said about the interaction structure of a modern network's
internal states. The evaluation is against exact values computed under an imputation rule the user picks, so a
"correct" interaction vector can still describe an artefact of the imputer rather than of the model. The paper also
concedes that visualising higher-order interactions is unsolved and that human-centric evaluation of whether these
explanations help a reader is future work, with information overload named as a societal risk. Finally, there are no
seeds or significance tests reported for the ranking swings; the ranking statement is qualitative across the ten
instances.

## What we take from it
Method, and the most concrete one this folder has for the gap run 1094 named. Two rules. First, if we score an
internal unit's importance, we also compute the pairwise interaction value for the pairs our units form, at minimum
for the pairs we claim are redundant or synergistic - and we report the order-one number beside it, because this paper
shows a single large interaction can drive the order-one score to strongly negative, which means an ordinary
single-unit importance ranking over our probes can be actively wrong in the presence of a synergy, not merely
incomplete. Second, the resolution knob is a free parameter with a measured trade-off, and we should state which
order we are reporting and why; "feature importance" with no order named is the k = 1 special case and should be
labelled as such. A warning about our own instruments: the estimator ranking in this paper flips by application, and
it flips in a way the authors can explain from the game's own interaction order - so if we pick one estimator for our
patching or attribution scores and never check how it behaves on a game whose dominant order differs, we are choosing
a winner for one structure and reporting it as a general result. A measure we can borrow directly: precision at five
against exact values on small games is a cheap known-answer test that does not need a planted feature at all, only a
game small enough to enumerate - which is exactly the regime our small-model probe experiments live in.

## Tags
unit: feature
form: direction
method: decomposition
eval: benchmark | prediction/simulation
goal: understanding | evaluation-of-methods
