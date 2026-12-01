# Transformers Represent Belief State Geometry in their Residual Stream

- **Key:** arxiv-2405.15943
- **Authors / organisation:** Adam S. Shai, Sarah E. Marzen, Lucas Teixeira, Alexander Gietelink Oldenziel, Paul M. Riechers; Simplex, PIBBSS, Pitzer and Scripps College, University College London, Timaeus, BITS
- **Date:** 2024-05-24 (v3, 2025-02-04)
- **Link:** https://arxiv.org/abs/2405.15943
- **Kind:** paper
- **Read from:** full text (Sections 1-5, Discussion and Limitations, Appendix A.5-A.8; Figures 1-7 through printed captions only, no value off a plot)
- **Relevance to us:** 3 (central)

## What they wanted, and why
If a model is trained only to predict the next token, what structure does that objective force into it? The authors argue the answer is fixed by computational mechanics rather than by architecture: an optimal predictor must track a probability distribution over the hidden states of whatever process generated its data, and the update of that distribution when a token arrives is itself a Markov process. They call the collection of reachable distributions the mixed-state presentation, and the shape those distributions make in a probability simplex the belief state geometry. Their programme is to go from the training process to a predicted geometry and then find it inside the network. That is the direction our own survey wants: not describing activations after the fact, but deriving what should be there and testing for it.

## What they studied
Transformers trained from scratch on synthetic sequences, not pretrained language models. The two data sources are small hidden Markov models: Mess3 (3 hidden states, tokens A/B/C, a fractal belief geometry in a 2-simplex) and Random-Random-XOR (36 belief states in a 4-simplex, many of which share a next-token distribution). The model is a 4-layer, 1-head-per-layer transformer with model width 64, head dimension 8, MLP width 256, context 10, ReLU and layer norm, trained with SGD (batch 64, learning rate 0.01, no weight decay, 1,000,000 epochs) in TransformerLens. Unit of analysis: the residual-stream vector at a given position, at one layer or at the concatenation of all layers.

## How they did it
Train the model on HMM output, then enumerate every input sequence of the context window and, at every position, record the residual activation. Because the ground-truth HMM is known, every prefix also has an exactly computable optimal belief distribution, so each activation can be labelled with a point in the simplex. Fit one affine map from activation to belief vector by least squares (an |S| x d matrix and a bias), and plot the activations projected through it. The test is whether the projected point cloud reproduces the predicted geometry, including its fractal fine structure. Controls: repeat the analysis at checkpoints through training; hold out 80 percent of input-activation pairs and train the map on 20 percent; and run the identical regression with the belief labels shuffled among inputs, which keeps the fractal's shape but destroys its correspondence to context. For the XOR process they additionally compare pairwise distances between represented belief states against pairwise distances between the ground-truth next-token distributions, and repeat the regression layer by layer and on the concatenation.

## What counts as an explanation here
A predicted geometric object with a derivation behind it: the belief simplex, and the map that carries it into the residual stream. The explanation is a claim about what the network computes (optimal Bayesian updating over a hidden state space) plus a linear readout that finds it. It is partial in a specific way the authors state: the geometry is recovered, the mechanism that implements the update in weights and attention is not identified anywhere in the paper.

## How they judged success
Visual agreement between the projected activation cloud and the computed belief geometry, coloured by ground-truth belief. Quantitative companions are the mean squared error of the regression, averaged over sequences, tracked across training checkpoints and across layers; a scatter comparison of ground-truth belief distances against represented distances; and the same scatter against next-token-probability distances, which separates "the geometry is contained in the next-token distribution" from "there is more in the residual stream". The shuffle control and the 1,000-repeat shuffle and split procedures are the null arms.

## What they found
The final residual stream of the Mess3 model contains the 2-dimensional belief geometry, fractal detail included, recovered through a least-squares map from 64 dimensions. The structure is not a static artefact of initialisation: it assembles over training, and regression error falls alongside cross-entropy loss. Trained on 20 percent of pairs, the map still recovers the geometry on the held-out remainder, and shuffled labels collapse the projection toward the simplex centre. For Random-Random-XOR the geometry does not appear in the final layer at all, but does appear in the concatenation of all layers, while Mess3 appears in individual layers and persists to the final one. Their distance comparison is the sharpest number: for XOR, represented distances track ground-truth belief distances far better than they track next-token distributions (R² = 0.95 against 0.31), so the model carries distinctions that next-token prediction alone does not require at the output; for Mess3 both correlate, as their theory predicts.

## Limits and open problems they name
All experiments are on HMMs with 3-5 states and 2-3 token vocabularies. For realistic data the belief simplex would be larger than the residual stream, so the representation would have to be compressed and the nature of that compression is left open. Computing ground-truth beliefs becomes intractable as the generator grows, so they need methods for settings where the answer cannot be computed. Everything is stationary and ergodic, while in-context learning is not. And they state directly that they have shown a representation and not a mechanism: no circuit implementing Bayesian updating is identified.

## What we take from it
A target for a predictive white-box model: a ground truth you can compute before you look at the network, and a linear map as the first thing to test for. Three things transfer directly. (1) **The shuffled-label null is run on the readout, not just on the geometry** - the same regression with permuted belief labels is a cheap arm that distinguishes a map that found context-dependent structure from a map that projects high-dimensional noise into a desired shape, and any geometry claim we make should carry it. (2) **Report the readout's error at several layers and at the concatenation, and let the comparison say where the information lives** - the XOR result is a worked example where the final layer is empty and the answer is only visible across layers, which is an argument against single-layer probing by default. (3) **A distance scatter against a competing feature set is the test of what the representation encodes** - plotting represented distances against belief distances and against next-token distances turns "it represents the world state" into a comparison of two R² values. Warning as well: the model is small, hand-trained on a known generator, and the geometry is one that the theory predicts from the training data; none of this demonstrates that a model trained on natural language contains a simplex.

## Tags
unit: layer
form: direction
method: probing
eval: prediction/simulation
goal: understanding
