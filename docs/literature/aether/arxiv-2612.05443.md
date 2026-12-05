# Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models

- **Key:** arxiv-2612.05443
- **Authors / organisation:** Amri Muhaimin, Mahardhika Pratama, Rizal Hamdan Arigusti (School of Computer Science and IT, Adelaide University); Sunu Wibirama (Department of Electrical and Information Engineering, University of Gadjah Mada)
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05443
- **Kind:** paper
- **Read from:** full text (v1 HTML: abstract, Sections 1-6, Tables 1-12 and the Figure 3 caption; the reference list read as entries only; no plotted value read)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Continual learning wants a model that picks up a stream of tasks without destroying what it learned earlier; domain adaptation wants a model that works on a new data distribution it was never labelled on. This paper joins them: a *source* learner has already gone through a task sequence on labelled data, and a *target* learner must go through the same sequence on unlabelled, shifted data, while the source images and labels are unavailable — a privacy and storage constraint. The authors argue the existing solution to this setting freezes the backbone entirely, so the target learner is too rigid to adapt, and it splits the classification decision across two decoupled branches. Their goal is a target learner that is plastic (a small set of weights that can move) while being isolated per task (so no task can overwrite another), and that can route an unlabelled test sample to the right per-task module without a task identifier.

## What they studied

A frozen CLIP ViT-B/16 image encoder plus its text encoder; the only trainable objects are rank-8 LoRA factors inserted in the query and value projections of every transformer block, one set per task. Four data sets are paired into 21 source→target problems: Office-31, Office-Home, VisDA (synthetic→real) and DomainNet (clipart↔sketch), all in the class-incremental setting with disjoint label sets per task and no task ID at test. Unit of analysis: a whole model's per-task accuracy and forgetting, with the per-task LoRA expert and the router's per-task feature statistics as the internal objects that get selected or compared.

## How they did it

For each task in the sequence: (1) on the labelled source task, train a fresh LoRA expert with cross-entropy; (2) compress that source task into a small set of synthetic anchors produced by Wasserstein-metric dataset distillation — synthetic images pushed until their frozen-backbone features match per-class K-means barycentres — and attach to each anchor its feature, soft label and image; (3) hand only the anchors and the source expert to the target side, discard the real images; (4) on the unlabelled target task, initialise a new expert from the source one, pair every target image with its nearest anchor by cosine similarity in feature space, and minimise a two-term loss — a KL from the expert's output to the paired anchor's soft label, plus a KL from the expert's output to the frozen CLIP's zero-shot output, to stop fine-tuning eroding CLIP's generalisation; (5) take each update with sharpness-aware minimisation, so the perturbation sits in the flat-minimum direction rather than the sharp one; (6) freeze this expert and add the task's mean and shrunk covariance of frozen features to a bank that is pooled into one shared covariance, and at test route each image to the expert whose mean is closest in Mahalanobis distance. Ablation removes each component; a separate variant fuses all experts into one shared module with an orthogonality constraint on gradients; an oracle arm hands the true task ID to the router to bound what routing costs.

## What counts as an explanation here

Not an explanation of a network's internals — a compositional engineering answer to "how does knowledge survive a sequence". The readable pieces are (a) a per-task expert, which is a declared partition of the parameter space naming which parameters belong to which task, and (b) a per-task Gaussian in feature space, which is a probe-like description of what each task's data look like. Neither is complete; both are selective by construction. Nothing here predicts a single forward pass.

## How they judged success

Average accuracy over all tasks seen so far (standard continual-learning metric) and average forgetting (peak accuracy minus final accuracy, averaged over earlier tasks), both on the unlabelled target test sets, mean and standard deviation over five seeds and per domain pair. Fourteen baselines, including the one prior source-free method. Controls: the ablation ladder over the three components, an oracle-task arm, a hyper-parameter sweep, and the fused-expert comparison.

## What they found

Across the 21 problems the method leads on three data sets and is second on VisDA behind the prior source-free method, with reported margins up to a fifth of accuracy on DomainNet and roughly fifteen points on Office-Home; the average forgetting stays in the low single digits on Office-31 and under eight percent on Office-Home. The clearest negative is the router: giving it the true task ID raises accuracy on VisDA, Office-Home and (by a wide margin) DomainNet, so a substantial part of the remaining headroom is routing error, not expert quality. Fusing all experts into one shared module with an orthogonality constraint loses a large amount of accuracy and roughly doubles or triples forgetting, even though it removes the linear growth in parameters — parameter isolation, not a clever regulariser, is doing the anti-forgetting work. Component ablations on Office-31 are small (within about a point) and the authors warn that data set is too easy for the ablation to separate the parts; on Office-Home removing all three costs about two points.

## Limits and open problems they name

The number of parameters grows linearly with tasks because each task carries its own expert; the routing policy is the acknowledged weak link and is what the oracle gap measures; the fused alternative fails and the authors attribute it to the magnitude mismatch between summed experts that scalar weights cannot correct. Not stated by them but visible in the tables: the fused arm is a single seed while the main arm is five, the ablation on Office-Home is over three seeds, and the gains are measured against baselines that mostly may use source data while only the two source-free methods cannot — so the source-free comparison proper is the pair of them.

## What we take from it

**Method:** the anchors are a transferable device — a compact, human-hostile artefact that carries a task's knowledge across a boundary instead of the data, used here as the stand-in ground truth for an unlabelled stream. **Measure:** the oracle arm is the right control for any router or selector — report the gap to a selector that knows the answer, because a large gap relocates the failure from the classifier to the selection step. **Warning:** the fusion ablation is a clean demonstration that a parameter-space partition is itself a mechanism, not paperwork; when we claim a probe or module "represents a task", we should say whether that identity survives being merged with its neighbours. **Shortcut:** the component ablations are within the seed spread on the easy data set, so a claim that each part contributes needs a data set whose classes and tasks are numerous enough to stress it.

## Tags

unit: weights
form: probe
method: training-interpretable
eval: downstream-task
goal: control/editing
