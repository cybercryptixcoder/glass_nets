# Which Sparse Autoencoder Features Are Real? Model-X Knockoffs for False Discovery Rate Control

- **Key:** arxiv-2511.11711
- **Authors / organisation:** Tsogt-Ochir Enkhbayar; Mongol AI (single author)
- **Date:** 2025-11-12
- **Link:** https://arxiv.org/abs/2511.11711
- **Kind:** paper
- **Read from:** full text (v1 HTML build: abstract, Sections 2-7 including Discussion limitations and Conclusion, Eqs. 1-10, Algorithms 1-2, Table 1 read row by row, Table 2 read row by row, Figure 1 read through its printed summary only; reference list read for sourcing)
- **Relevance to us:** 3 (central)

## What they wanted, and why
The target is not explaining a feature but deciding which features deserve an explanation at all. An SAE gives thousands of latents; a researcher correlates each with a downstream label and keeps the ones that look good, and that procedure has no guard against the number of latents tried. The authors want a selection rule that comes with a stated, provable cap on the expected fraction of false positives among the features it keeps, so that later mechanistic work starts from a filtered dictionary instead of a cherry-picked one. The larger goal is to move interpretability toward the reporting conventions of genomics, where "how many discoveries survive correction" is the standard claim.

## What they studied
One model: Pythia-70M, residual stream at layer 3, with the released `pythia-70m-deduped-res-sm` SAE (32,768 latents, expansion factor 8 over the hidden width). Task: SST-2 binary sentiment from GLUE, 4,096 training-split sentences. Unit of analysis: **the individual SAE latent's activation time series across the 4,096 inputs** — a per-feature design matrix, not a direction, not a circuit.

## How they did it
Two stages. First, a hard reduction: rank all 32,768 latents by mean absolute activation ("energy") and keep the top 512, purely so that the sample count exceeds the column count for covariance estimation; the rest of the dictionary is never tested. Second, Gaussian Model-X knockoffs on that 512-column activation matrix: the covariance is estimated with ridge regularisation (lambda 0.002), an equi-correlated diagonal S is set with s capped at 0.95, and a synthetic knockoff column is sampled for each latent so that each knockoff has the same correlation structure as its original but no relation to the label. Originals and knockoffs are then stacked into a 1,024-column design, an L1-regularised logistic regression is fitted to sentiment, and each latent gets the difference between the absolute coefficient on its real column and on its knockoff column. The knockoff+ threshold is computed from the count of statistics past +t against the count past -t, and every latent above the threshold is declared real. Crucially the label is used only for the coefficient fitting — the null comes entirely from the knockoff construction, whose validity depends on the feature distribution being correct, which here is assumed Gaussian after centring and ridge smoothing.

## What counts as an explanation here
Nothing descriptive. The output is a **selection set with an error guarantee**: a list of latent indices that survive a threshold derived from a self-built null, plus a per-feature signed statistic whose size is read as evidence strength. It says a latent is associated with the task, and how strongly relative to its own knockoff, and nothing about what the latent means. The authors are explicit that interpretation is out of scope and would have to be layered on top.

## How they judged success
The headline claim is the finite-sample FDR bound of the knockoff+ procedure at target q = 0.1, which is taken from the knockoff literature rather than re-derived or simulated here. Alongside it they report the raw count selected (129 of 512), the threshold statistic (0.158), a "signal-to-noise ratio" defined at selection as the mean statistic of selected features over the mean absolute statistic of rejected ones (5.40x), and Cohen's d between the two groups (1.79). A trained classifier on the 512 energy-filtered latents is reported at 77.4% training accuracy and log-loss 0.467. There is **no permuted-label run, no null-SAE or random-dictionary baseline, no comparison selection procedure** (correlation thresholding, FDR-corrected univariate tests, a Bonferroni cutoff), and **no held-out evaluation of whether the selected features generalise**.

## What they found
129 of the 512 examined latents survive at the stated target, i.e. roughly a quarter; the rest are recorded as noise or as actively misleading, with 332 of 512 statistics positive overall and a minimum of -0.445 at latent 12340. The selected group's mean statistic is 0.363 (sd 0.263) against 0.011 (sd 0.089) among rejected features. The top-ranked latent 8905 fires on 74% of inputs; latent 26371 ranks third despite firing on only 5.2%, which the authors read as a narrow but strong feature, and latent 1281 ranks second with the largest energy score in the table. Activation rates among the top ten span 5.2% to 74.2%. **The 77.4% figure is a training accuracy on the same sentences used to fit**, which the paper does not flag and which is therefore consistent with the claim that the features carry signal but is not evidence of it. The authors' strongest substantive statement — that about a quarter of highly active features are real — is exactly the number the procedure was pointed at, and the paper offers nothing independent of the procedure that tests it.

## Limits and open problems they name
The reduction step (top 512 by energy, chosen to make covariance estimation possible) is named as a limit and as a possible miss of rare-but-important latents; hierarchical and approximate-knockoff routes are floated for the p much greater than n case. Cost scales quadratically in p. Validity is bought with the Gaussian surrogate, which the abstract states as the working assumption. Single model, single layer, single dataset, single task. The paper names causal interpretation as absent: association with the task is not established as a mechanism.

## What we take from it
**A framing, and a warning about the size of the claim behind it.** The framing is worth importing wholesale: features enter our pipeline as *candidates under a null*, and what we report is a selection with a stated false-discovery budget rather than a list of latents that looked good. The mechanics are reusable and cheap — a synthetic matched-covariance column per candidate, difference of L1 coefficient magnitudes, knockoff+ threshold — and they need no ground truth about what the feature means, which suits our situation where the "online features" are unknown. **The warning is that the guarantee is only as good as the joint distribution the knockoffs were drawn from**; with a Gaussian surrogate, ridge-smoothed covariance and equi-correlated S, a latent whose activation is heavy-tailed or bursty is not covered, and the paper reports no calibration check (no knockoff-by-construction feature planted in the matrix, no label permutation to confirm the procedure's stated FDR is actually met at q = 0.1). Their 5.40x separation is a *description of the selection*, computed from the same statistics the threshold was set on, so it cannot distinguish a good filter from a threshold that happened to slice a smooth distribution. Take the framing and the machinery; take none of the numbers as validation. Second, and this is the thing the folder has been asking for at the per-feature level: **the unit of evidence here is a single latent, and the null is a synthetic copy of that latent rather than a random set of other latents** — cheaper than a random-draw baseline and matched on covariance by construction, which is a recipe we can run on our own dictionaries tomorrow.

## Tags
unit: feature
form: probe
method: SAE | other
eval: benchmark | downstream-task
goal: evaluation-of-methods | understanding
