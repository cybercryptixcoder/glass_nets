# Supervised Hebbian Class Networks: Regression Without Backpropagation

- **Key:** arxiv-2612.01030
- **Authors / organisation:** John Loverich (independent; code released on GitHub)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01030
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The author wants to train multi-layer networks without backpropagation, and without either of the usual crutches that appear in such attempts: no separately fitted linear readout, and no gradient formed by walking derivatives back through the layers. The proposal is to extend an earlier supervised Hebbian *classifier* to regression problems, where the output is a number rather than a category, and then to show that the same rule scales to a fully connected autoencoder on a face dataset and can generate images from sampled embeddings. The larger ambition stated at the end is an alternative credit-assignment story — a neuron that can be told, by a sign arriving from the far end of the network, whether to strengthen or weaken what it is doing — and the three demonstrations are meant to show it is not confined to toy classifiers.

## What they studied

Fully connected networks of signed, competing hidden units, trained by an entirely local rule. Three tasks: a one-dimensional discontinuous sine fit (up to twenty-four hidden layers of width sixty-four); an implicit image representation that maps pixel coordinates to red, green and blue on a single astronaut photograph (twelve layers, four hundred thirty-two units each, about two million learned numbers); and a dense autoencoder on CelebA at sixty-four by sixty-four pixels, whose output layer predicts twelve thousand two hundred eighty-eight colour values through a two-hundred-fifty-six-unit bottleneck and whose five layers hold about eighty-one million learned numbers. The unit of analysis is the connection: every weight is updated from the activities at its two ends and from an error sign taken from the final prediction.

## How they did it

Each output is treated as a *class*; a prediction below its target gives a teaching sign of plus one, above gives minus one, and within a tolerance gives zero. A hidden unit's own teaching sign is the class error sign multiplied by the sign of its own activity, so a unit active with either sign is told either to grow or to shrink, and the per-connection contribution is the input times the absolute activity times the error sign. Neurons in a layer compete: either the largest-magnitude few keep their signed values and the rest are silenced, or every unit is attenuated by a Gaussian function of how far its magnitude falls short of the pool maximum. For the coordinate networks each layer sums its signed activities per output and the layers' sums are averaged, so every depth holds an estimate of the answer. Weights move by a sign update taken from a momentum-smoothed average of the recent contributions, normalised so a unit's whole step vector has bounded length and divided by a term that shrinks weights at highly active units; each unit additionally modulates its own step by how well the signs of its current contributions agree with its history, in the spirit of an old adaptive-step rule. Updates for all layers are computed from activities recorded on one forward pass, so encoder, bottleneck and decoder move together from the first minibatch. Where the output space is far larger than a hidden layer, each hidden unit is assigned a fixed group of output channels with alternating add/subtract weights and sums their error signs into a vote; opposite votes cancel, and cancellation is used as a per-image signal to reduce that unit's step. Generation is done by fitting a mixture of low-rank Gaussians over the eight leading principal directions of the trained embeddings and decoding samples with the trained decoder.

## What counts as an explanation here

Nothing about the network's internals is interpreted; the paper's content is a *learning rule* and an argument for why it is legitimate. The closest thing to an explanation is the stated principle — that the magnitude of a unit's activity says how much it contributes and the final error sign says which way to move — plus the vote bookkeeping that stands in for a derivative in the autoencoder. It is a procedure, not a description, and it makes no prediction about the behaviour of a network it did not train.

## How they judged success

Fit quality only, with no comparison to any backpropagation baseline of matched size or budget. Curve fit: median and range of test root-mean-squared error over three seeds per architecture, on held-out interleaved grid points. Implicit image: the sum of squared differences over all colour values of one image. Autoencoder: mean squared reconstruction error per image over a validation subset and the official test split, for one run at each of two training tolerances, plus a single earlier comparison of two step-size rules on a narrower decoder. Generation is shown as a small grid of samples with no distributional metric. The Gaussian competition width for the curve fit was chosen using the same test points that are then reported, which the paper states.

## What they found

Deeper Hebbian stacks do better on the discontinuous curve: at width sixty-four the median test error roughly halves and then halves again as depth grows from four to twelve to twenty-four layers, though the ranges at twelve and twenty-four overlap. The coordinate network reproduces the photograph recognisably at a total squared error of about eleven and a half over the colour values, and the per-layer figure shows the deepest layers contributing most of the detail. On CelebA, letting channels within thirteen and a half per cent of their target give no teaching sign both speeds and improves reconstruction relative to demanding exact matches, and the vote-derived hidden step lands within a fraction of a point of a hand-chosen fixed fraction of the output step on the narrower decoder — the author reports this as a near-tie. Generated faces are recognisable with blurred hair and fine detail. The honest summary the paper gives itself is that the same rule trained all three networks but that step size still had to be tuned.

## Limits and open problems they name

Scaled-up tasks — a diffusion transformer, a radiance field, text-to-surface generation — are named as future work, which is to say they are untested. The step-size rules need more systematic treatment, including a search for Hebbian analogues of the hand-designed optimiser rule they borrow. Whether pool width can be chosen from initial activities alone is called an open question. The demonstrations are a curve, one image, and a fully connected autoencoder, the last requiring three passes over CelebA. Beyond what the authors state, the entry records two more limits: there is no backpropagation comparator anywhere, so nothing in the paper bears on whether the rule is competitive rather than merely functional; and the training tolerance, the pool widths and the step schedule are all chosen per task, so the claim is that a principle carries across tasks, not that a recipe does.

## What we take from it

Two things. First, a **coarse-to-fine measurement device**: a probe whose output lives at many depths can be read at each depth separately and as the running average through that depth, which converts a single end-to-end score into a profile showing where the answer is actually assembled — cheap to compute from one forward pass, and directly applicable to reading a network we did not train. Second, a **counterfactual-as-teacher framing**: the label that trains a unit is nothing but the sign of the network's own error on that example, which is exactly the quantity an explanation should be able to compute for a hypothetical change. The warning is equally usable: this paper reports sign-based training that works with no comparator and no intervals across most settings, so a *functional* result is not evidence about *why* it works — the same standard we should apply to our own probes before claiming a mechanism.

## Tags

unit: weights
form: program
method: other | training-interpretable
eval: prediction/simulation | downstream-task
goal: science | understanding
