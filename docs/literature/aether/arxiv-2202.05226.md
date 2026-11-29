# Deadwooding: Robust Global Pruning for Deep Neural Networks

- **Key:** arxiv-2202.05226
- **Authors / organisation:** Sawinder Kaur, Ferdinando Fioretto, Asif Salekin; Syracuse University
- **Date:** 2022-02 (v1 stamp 2022-02-10)
- **Link:** https://arxiv.org/abs/2202.05226
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Compressing a network is a normal deployment step, and the authors take two costs for granted: pruning loses accuracy, and it loses adversarial robustness - often more of the second than the first. Their starting observation is narrower and more useful than that: the robust-pruning literature they compare against has to prune **layer by layer**, a fixed fraction per layer, because a purely magnitude-based global prune leaves some layer empty and the network disconnected. So the constraint that made layer-wise pruning necessary was never a claim about which weights matter, it was a damage-avoidance rule. The paper asks whether the pruning objective itself can keep the network connected, so that pruning is free to be global and uneven. If it can, then the per-layer pruning profile becomes an *output* of the method rather than an assumption, and the profile is exactly the kind of artifact a white-box reader would want: a printed record of which parts of the network the procedure decided it could afford to lose — with the caveat this entry keeps, that the record is produced by an objective which also contains the accuracy and robustness terms, so it is not an independent measure of importance.

## What they studied

Small convolutional image classifiers only: VGG-16, VGG-13, ResNet-18, ResNet-34 and three Wide-ResNet widths (28-1, 28-2, 28-4) on CIFAR-10, SVHN and MNIST. The unit is **the parameter set as a whole**, indexed by a learned continuous mask - one mask entry per weight in the network, scored jointly rather than layer by layer - plus, as the interesting second object, **the per-layer pruning percentage** that the mask produces. Two categories of starting checkpoint are kept distinct throughout: a *robust* model, adversarially trained, and a *generic* model trained for accuracy only. Nothing inside the network is read: no activation, no neuron, no single weight is inspected as an object.

## How they did it

1. Write pruning as a constrained problem: minimise the ordinary training loss over a binary retention vector while forcing the adversarial loss to zero and the number of retained weights to a target.
2. Because that is a mixed-integer program, relax the binary vector to the unit interval and lift both constraints into the objective with two multipliers, one for the adversarial term and one for the size violation.
3. Alternate: gradient steps on the relaxed mask, then a dual-ascent step that raises whichever multiplier is still violated - size too large or robustness loss too high - recomputed after every epoch.
4. Use as the robustness surrogate inside the pruning step a differentiable proxy: the squared logits should concentrate on one class, so samples far from a decision boundary get a low proxy value (after Tran et al.).
5. Remove the weights left below threshold once the mask settles, then **fine-tune the survivors with a knowledge-distillation loss** that has three terms - hard labels, the teacher's soft distribution, and a loss on adversarially perturbed copies of the input.
6. Generate those perturbed copies with a cheap variant of FGSM that cycles the perturbation size over a list of values as training proceeds, instead of a multi-step PGD attack, and claim a large saving in attack-generation time at comparable robustness.
7. Evaluate at every pruning level from 90 % to 99 %, from both robust and generic starting models, and score benign and perturbed test accuracy separately.
8. Ablate the pieces one at a time: drop the accuracy term from the pruning objective, swap the fine-tune loss for vanilla distillation and for the adversarial-distillation recipe of Papernot et al., swap the cycling FGSM for plain FGSM and for PGD, and swap the two robustness terms between the two stages.

## What counts as an explanation here

None, and the paper does not offer one. What it produces that a white-box reader can use is a **printed profile**: the fraction of weights removed in each layer, per method, at a stated pruning level (Figure 1 for the comparison, and the appendix figures across pruning levels). The pattern it reports is that the first several convolution layers and the final classifier layer are pruned least and the middle fully connected block most, and that pruning from a generic start without the accuracy term wipes out a middle block entirely, leaving no path from input to output. That profile is a by-product of the optimisation, but it is a real observation about the checkpoint: at 99 % sparsity the surviving network is concentrated where the procedure decided the loss would tolerate it.

## How they judged success

Two accuracy numbers per cell, and nothing else: empirical benign accuracy and empirical robust accuracy under a PGD attack, reported separately for each dataset, architecture and pruning level. The headline baselines are Hydra (the only robust-pruning method they consider strong), ADMM and least-weight-magnitude pruning, and all baseline runs are reproduced from released code and released checkpoints. The authors also name their own ablation on the fine-tuning loss, the perturbation generator, and the two robustness terms exchanged between stages. There is a ten-seed repeat for one configuration and a PGD step-count sweep. No statistical test, no interval anywhere outside that one repeat, and no human or held-out-judge check, since everything is image accuracy.

## What they found

The main table reads as a robustness result more than an accuracy one. On CIFAR-10 with VGG-16 pruned from a robust start, benign accuracy is close to Hydra at 95 % and lower at 99 % (78.9 and 73.2 against 86.9 and 86.25) while robust accuracy is far ahead (48.7 against 97.15, and 41.7 against 96.93) - a gap the authors print as +43.88 and +52.82 points in their own delta column at those two levels. At 90 % the same pair is 49.5 against 96.62 with benign 80.5 against 89.28, so the *distance* between the two methods grows as pruning gets harsher, which is their central claim. The robustness is not merely carried over from the starting checkpoint: with a generic (non-adversarially-trained) start on the same architecture, the pruned model reaches 96.62 robust where the starting model had 70.12, and they quote a mean gain across the full sweep of 19.5 points from generic starts and 9.17 from robust starts. They also report pruned models reaching robust accuracy above their own starting model (99.72 against 78.72 for ResNet-18, 99.83 against 81.41 for ResNet-34) with benign accuracy higher too on those two, and mixed on the smaller nets - VGG-13 moves from 76.24 to 77.62 benign (77.44 to 96.43 robust), while WRN-28-1 falls from 69.22 to 50.37 benign even though its robust accuracy climbs from 71.79 to 98.12. The component ablations are the cleaner results: removing the accuracy term from the pruning objective leaves a model the paper prints as 10 / 10 at both 95 % and 99 %, and plain least-weight-magnitude pruning followed by their own fine-tune also reads 10 % benign, which the authors attribute to a disconnected network. Their own ten-seed repeat at 99 % gives 86.25 benign and 96.93 robust with standard deviations 0.177 and 0.396.

## Limits and open problems they name

The paper has no limitations section; the closest thing is a "Related work and Limitations" heading whose limitations belong to the baselines. What it concedes in passing is specific though: the Lagrangian relaxation is stated not to guarantee that the constraints are met exactly, the three fine-tune coefficients are tuned per configuration by a Bayesian search maximising robustness, the "three times faster" attack-generation claim is a single hardware sentence with no table, multi-step pruning is reported as equivalent to single-shot only in the appendix and only for one configuration, and training the same procedure from a random initialisation collapses to about 10 % robust accuracy, which the authors repeat as the known failure of training sparse from scratch rather than as a limit of their method.

## What we take from it

Three things, and the first is a **method** the folder has not had: a pruning objective that keeps the network connected *without* a per-layer budget. The mechanism is almost embarrassingly simple - the ordinary accuracy loss is unbounded below a disconnected network, so a mask that kills a whole layer pays for it immediately, and global pruning becomes safe. This is worth copying whenever our own selection procedure would otherwise need a per-layer or per-head quota, because the quota is the thing that hides which component matters.

The second is a **framing** about what a pruning profile is. The per-layer curve is not a statement about importance in the sense our probes want - it is a statement about *tolerance at a fixed sparsity target*, and the two are different objects. The paper's own evidence that they are different is the generic-start result: the same profile, reached from a checkpoint that was not robust, yields a robust model, so the profile alone does not determine the property. A white-box model that reads a pruning profile as an importance ranking is making exactly the inference this paper leaves untested.

The third is a **warning** about how a robustness gain should be reported, and it is the strongest of the three. Robust accuracy here is measured under the *same PGD attack family* that the fine-tune's cycling-FGSM was built to approximate, and the only test the paper runs against a stronger attack is a step-count sweep within that family, which returns near-constant numbers (92.75 to 93.09 at 99 % pruning across 10 to 1000 steps, standard deviation 0.158). The numbers that show a pressure-free region of attack space would be numbers from a different attack family, and there are none. Add to that the coefficient search that maximised robust accuracy on the evaluation distribution, and the honest reading of "robust accuracy 96.93" is: robust to the attack that was co-designed with the defence. Our own entries should print which attack generated the training perturbations beside which attack scored them - here, cycling FGSM trained and PGD scored, which the authors do say, but the near-constant step-count sweep is presented as evidence of strength when it is evidence of stability within one family.

## Tags

unit: weights
form: description
method: weight-analysis | training-interpretable
eval: ablation | downstream-task
goal: control/editing
