# Adaptive Feature Selection in CNNs through a Novel Feedback Mechanism

- **Key:** arxiv-2612.05712
- **Authors / organisation:** Chandan J and P. S. Sastry (Indian Institute of Science, Bengaluru; Sastry also at Vidyashilp University)
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05712
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Cortical vision has far more descending than ascending connections, and convolutional networks have almost none; the authors take that asymmetry as a gap worth closing in a way that a pretrained network can accept. Their proposal keeps the feed-forward classifier exactly as it is and adds a small second network that looks at the finished first pass and decides, for this one image, which of the network's filters should have been allowed to speak. The attractive part of the idea for us is its form: the selection is a hard binary mask over channels at several depths, so "the model used this set of units for this input" is a literal fact of the computation rather than an interpretation of it. The authors motivate it with a working assumption we should note — every filter is needed for some image or another, so relevance is per-input rather than global — and they leave the biological metaphor at the introduction.

## What they studied

Three standard classification backbones: ResNet-18 and ResNet-34 (feedback injected at the outputs of residual blocks 2, 3 and 4, with 64, 128 and 256 channels) and VGG-19 (feedback at the block-1 to block-4 outputs, 64 to 512 channels), plus a small six-layer convolutional network as a capacity control. The unit of analysis is the channel group at a block boundary and the binary vector that switches it on or off for a given image. Data span five disjoint ten-class ImageNet subsets, each class carrying 1,300 training and 100 test images, Caltech-101, Caltech-256, Tiny ImageNet, Flowers-102, a 32-pixel ImageNet variant, and full ImageNet-1K on architectures taken pre-trained from public releases. Nothing is read inside a filter; the paper characterises which filters are on, not what any of them computes.

## How they did it

Iteration one applies an all-ones mask, so the first pass is the ordinary network and produces q₁ together with the pooled output of the last convolutional block. A feedback generator — a one-hidden-layer MLP taking the pooled features concatenated with the class probabilities, with its input-to-hidden weights shared across blocks and a separate sigmoid head per block — then emits one score per channel per block, thresholded at 0.5 to give the mask for iteration two. Iteration two re-runs the same weights with the mask applied before each gated convolution, yielding q₂, which is the served prediction. Training is deliberately two-stage: the backbone is first trained on q₁ alone for 30 epochs, then frozen while the generators are trained on q₂ with a straight-through estimator through the binariser. The stated reasons are that the filters should be settled before something learns to select among them, and that the whole device can be bolted onto a pre-trained network by training only the selector. No iteration beyond the second is used, and the paper measures why.

## What counts as an explanation here

A per-input mask: for each image, a set of channels at each gated block, plus the mask's Hamming distance to the masks of other images. It is an operational record of which units were permitted to contribute, not a description of what they mean, and it is partial by construction since only the blocks that receive feedback are gated. The paper does use the mask as an explanatory instrument in one place — gradients are propagated only through selected filters to sharpen saliency maps — and it is careful to present that as an illustration rather than as a measure. The mask is also used as the input to a prediction in the weak sense that Hamming distance within a class is claimed to follow perceived image similarity.

## How they judged success

Top-1 accuracy (mean and standard deviation over ten repetitions) and expected calibration error with ten confidence bins, both against the frozen feed-forward network as the direct control. Eighteen competing methods appear in a common-backbone comparison, re-implemented inside ResNet-18 and also run in their own original architectures. Calibration is additionally checked after temperature scaling fitted on a validation set, reporting ECE, negative log-likelihood and Brier score. Specificity claims are supported by counting distinct masks per block over 13,000 images, by bitwise intersection and union of masks across a dataset, and by comparing within-class with between-class Hamming distance distributions. The central claim — that the selected filters are the relevant ones — is tested by a same-size random-mask control, and a ladder of ablations covers iteration count, block subset, generator architecture, gate estimator, normalisation statistics and generator input.

## What they found

Feedback raises accuracy on every dataset and every backbone. On the five ten-class subsets ResNet-18 moves by between 0.03 and 0.037 and ResNet-34 by between 0.017 and 0.029, with VGG-19 gaining least (0.014 to 0.025); Tiny ImageNet gains about 0.014 on the ResNets and 0.005 on VGG-19, and full ImageNet-1K gains 0.012, 0.006 and 0.011 respectively. Calibration improves by more than accuracy does: ten-class ECE on ResNet-18 falls from 0.028 to 0.005 on the first subset, from 0.034 to 0.003 on the third, and from 0.164 to 0.07 on Tiny ImageNet, with the same direction everywhere. The scaled-temperature comparison on Flowers-102 is the sharpest single result: the feed-forward network at 0.051 ECE, temperature-scaled to 0.043, still sits above the gated model at 0.005 before any rescaling, and the gated model's fitted temperature is 1.0.

The specificity evidence is coherent. At block 4 of the ResNets more than 12,000 distinct masks arise from 13,000 images (about 11,500 for VGG-19), while lower blocks produce far fewer (1,368 and 8,285 for ResNet-18 blocks 2 and 3 on one subset). Within a dataset every filter in the gated blocks is used by some image (250 of 256 at block 4) while on average 69 percent are used for any one image, and blocks 2 and 3 use 92 and 85 percent respectively — so the selection is easier to justify as image-specific at depth, exactly where the masks are also most diverse. Replacing each mask with a random mask of the same size drops accuracy from 0.942 to 0.71, which is lower than the ungated network. Same-class images that look alike get nearly identical masks and visually different ones get distant masks, and within-class Hamming distances are tighter than between-class.

In the shared-backbone table the gated ResNet-18 leads on seven of nine datasets (second on Caltech-101 and on one subset) at 0.942 on the first subset against 0.912 ungated, with the best competitor GaterNet at 0.935 and the cross-class feature-modulation methods from 0.914 to 0.956; ECE for the competitors spans 0.034 to 0.42 where the gated model stays lowest. Ablations behave: a second feedback iteration changes only 2.22 percent of block-4 bits on average and no accuracy, single-location feedback recovers much of the gain only when the generator was trained for that location, five generator designs land between 0.941 and 0.944, and end-to-end training reaches 0.925 against 0.942 for the two-stage recipe.

## Limits and open problems they name

The summary claims are broad, but several are weaker on inspection than the headline suggests. The common-backbone comparison uses ResNet-18 implementations that the authors say beat the competitors' own architectures, so part of each margin may be a favourable re-implementation; the original-architecture tables are relegated to the appendix and show much larger gaps (0.770 for one method against 0.942) that the entry does not treat as the fair comparison. Intervals are over ten repetitions, and most of the accuracy margins are a few thousandths on 1,000 test images, so several single-dataset differences sit inside plausible noise even though the direction is consistent. Feedback only reaches three or four block boundaries, so the claimed "subset of features for this image" covers a fraction of the network, and the masks at blocks 2 and 3 retain 92 and 85 percent of channels — an on-average selection, not a sparse explanation. The saliency result is illustrative with no quantification. The inference cost doubles the pass (3.627 extra GFLOPs and 0.261 extra milliseconds per image at 224 pixels) and the launch of a second pass. The paper names no open problem about transfer to detection, segmentation or non-classification heads, and offers no argument that the mask is the mechanism rather than a correlate of the class.

## What we take from it

Three transfers. **First, a per-input hard mask is the cheapest form of an interpretable site we have seen**, and it comes with a built-in control the folder should copy: replace the mask with a same-size random mask and report the drop. Here that control is the strongest evidence in the paper, and it costs one inference run. **Second, the two-stage recipe separates the reading from the reading instrument** — freeze the network first, then fit the selector, so the selector describes settled features instead of co-adapting with them; that is exactly the discipline our probe programme needs, and it also gives the paper a way to attach to a pretrained model. **Third, calibration moved far more than accuracy**, so an intervention that touches which units are allowed to contribute changes the confidence geometry of the network disproportionately; if we ever report a gain in accuracy alone we are discarding most of the effect. A warning accompanies these: a selection that is dense at shallow blocks is a reweighting, and the paper's own numbers say the "feature selection" story only starts to bite in the deepest gated block.

## Tags

unit: layer
form: steering
method: other
eval: ablation
goal: understanding
