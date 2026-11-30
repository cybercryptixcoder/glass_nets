# Successor Heads: Recurring, Interpretable Attention Heads In The Wild

- **Key:** arxiv-2312.09230
- **Authors / organisation:** Rhys Gould, Euan Ong, George Ogden, Arthur Conmy; University of Cambridge (Conmy independent)
- **Date:** 2023-12-14
- **Link:** https://arxiv.org/abs/2312.09230
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

The recurring complaint in mechanistic interpretability was that good, reusable explanations exist for toy models and small networks but very little transfers to the models people actually run. The authors take the universality hypothesis as the thing worth testing directly: if the same internal representations reappear across architectures and scales, then work on small models is the right investment, and if they do not, methods that scale must be built instead. Their chosen test case is a behaviour narrow enough to state in one line - advancing to the next element of an ordered sequence, so "Monday" becomes "Tuesday" - and they ask whether a single, human-legible mechanism implements it across two to three orders of magnitude of parameter count. The larger goal is a complete shallow path through a real model, from embedding to unembedding, that can be checked causally rather than described.

## What they studied

Fifteen-plus pretrained language models: GPT-2 variants from small upward, the Pythia suite from 31 million to 2.8 billion parameters, and Llama-2 at 7 and 13 billion (the paper names a ceiling of at least 12 billion, which is the Llama-2 13B model under a looser count). The unit of analysis is the **attention head**, read through its effective OV circuit, with two further units underneath it: the **linear direction** in MLP-0 activation space (their "feature", and specifically the mod-10 features) and the individual **MLP-0 neuron**. Data is a hand-built succession set of eight task families (digits to 200, number words, cardinals to tenth, days, day prefixes, months, month prefixes, letters) plus 128 randomly sampled length-512 contexts from The Pile and 64 numbered-listing prompts.

## How they did it

They build an "effective OV circuit" by inserting the first MLP block into the classic path: embedding, then MLP-0, then the head's OV matrix, then the unembedding, with the unembedding-on-the-outside views giving a matrix whose columns index input tokens and whose rows index output logits. A head counts as performing succession on a token when that column puts more logit on the token's successor than on any other member of its task family; a head is called a successor head when it does so for more than half the tokens, and that proportion is the succession score. Having located the strongest successor head in Pythia-1.4B, they do a case study on it. They learn two complementary linear projections - an index-space map and a domain-space map constrained to sum to the identity - by training on random token pairs so that mixing the index of one token with the domain of another reconstructs a valid third representation, and they check the reconstruction by decoding it back through a separately learned output-space map. They train a sparse autoencoder on MLP-0 activations of numeric tokens (512 features, sparsity weight 0.3, 100 epochs, repeated over 100 training runs) and ablate each feature to find the one whose removal costs the successor the most logits. They validate the resulting features two independent ways - a linear probe predicting the residue mod 10, and neuron-level ablation over the top MLP-0 neurons - and then use the features for vector arithmetic by subtracting the source residue's feature and adding the target residue's. Finally they move to natural text, ablating the successor head in 128 Pile contexts under direct-effect mean ablation and classifying each important prefix into one of four behaviours.

## What counts as an explanation here

A named component with a stated input-output function, plus a circuit diagram of the shallow path that carries it - not a complete description of the model. The claim is partial in a way they say out loud: the inside of the head is not opened up, only its OV map's effect on tokens; the mod-10 features explain the residue arithmetic but provably miss other numeric information; and the polysemanticity section describes four behaviours without claiming the list is exhaustive. It is predictive in a narrow sense - the arithmetic table predicts which edits will successfully re-target a token, and the ablation study predicts where loss appears on natural data.

## How they judged success

Succession score (proportion of task tokens crossed) across fifteen-plus models; top-1 decoding accuracy for the compositional decomposition on held-out token pairs and on Roman numerals held out of the dataset entirely; the share of tokens in each mod-10 class that share the same most-important feature; cosine similarity between the probe rows and the SAE features; how often the top MLP-0 neurons' firing period equals ten; the fraction of arithmetic-table cells whose edit moves the maximum to the successor; and on natural data, mean-ablation loss increase, with five alternative ablation variants (indirect and total effect, mean and resampling) reported as a robustness check. No confidence intervals appear anywhere in the paper.

## What they found

Successor heads appear in every model family tested, from 31 million up to the largest, and one head tends to dominate: in Pythia-1.4B the best head's score is eight times the next best. The compositional decomposition works: top-1 output-space decoding is exactly 1.00 on the held-out token pairs, and Roman numerals - never in the training data - decode correctly except for I, V and X, which the authors attribute to those being single letters indistinguishable from letters at positions nine, twenty-two and twenty-four. Successor decoding on the same Roman set then collapses to 0.125, which they read as evidence that the index projection carries more than the pure index. The mod-10 structure is visible from three directions: the modal most-important feature is shared by a mean of 58.5 per cent of tokens in its residue class; the linear probe reaches cosine similarity 0.70764 with the SAE features and predicts residues for 94 of 102 unseen non-numeric tokens, with the eight failures listed and mostly explained; and the top MLP-0 neuron ablated for succession fires periodically with the most common period being ten. On The Pile, the head is interpretably polysemantic - successorship dominates, with acronym formation and greater-than behaviour appearing as substantial minorities, and copying negligible. In the numbered-listing probes the head is the winning head on all 64.

## Limits and open problems they name

The features explain residue but not the head's prefer-larger-values asymmetry, so something else numeric must supply that; the features fail to steer the day and letter tasks; the index projection looks like it slightly over-captures, so the successor head on reconstructed representations degrades out of distribution; the SAE training set is dominated by digits, by their own admission, so only numeric features are trusted, and non-numeric generalisation is checked through logits rather than feature activations; and the natural-data section shows the head is important but does not, in the main text, show it is necessary - that is pushed to an appendix case study. Moduli other than ten are only partly probed: only some pass out of distribution, and the six worst are exactly the primes between five and twenty-five.

## What we take from it

**A measure, and it is the sharpest single-component locator in the folder so far.** Succession score is a property of the *weights alone*: it never runs the model on a task, never patches an activation and never fits a classifier. It reads a three-matrix path and asks how often a column's argmax is the successor. Dense probes in this folder locate a behaviour in activation space; this locates it in the parameter matrix and then verifies it causally afterwards. **A framing:** "weak universality" is a testable standard - the same abstract representation, recovered independently in different architectures and scales - and it is a better-named target than "the circuit is the same". **A shortcut:** the mod-10 construction is a recipe for turning a descriptive feature into an arithmetic operation (subtract one, add another, check which token's logit wins), and its failure mode is informative in itself. **A warning, and it is the one to carry forward:** the feature is the thing that gets published and the residual is the thing that gets buried. Their genuinely load-bearing artifact is the SAE decomposition, and the *bias to larger values* - which is a large, visible, weights-level effect - is invisible in the features they built on top of it. **A second warning:** they probe the substrate (moduli two to twenty-five) and ten wins on out-of-distribution performance while seven and twelve, which is what the calendar tasks would want, fail outright - so the feature basis was chosen by the data, not by the task, and a white-box model that assumed the task's own modulus would have been wrong.

## Tags

unit: head
form: graph | direction | dictionary
method: weight-analysis | SAE | probing | ablation | steering
eval: patching | ablation | prediction/simulation | benchmark
goal: understanding | science
