# Certifying Remaining AUC with Selective Verification

- **Key:** arxiv-2612.01729
- **Authors / organisation:** Peida Li (no institutional affiliation given in the build)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01729
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

A validation set can show that a new candidate beats an existing score; it cannot say whether any score at all, restricted to the same recorded inputs, could still buy a worthwhile gain. The authors want a number for the *remaining* headroom of a frozen score - the gap between its AUC and the best AUC achievable from the same declared inputs - that is valid as a one-sided confidence bound under partial verification of the reference label, and that can therefore be used as a stopping rule: stop searching for a better model when the bound falls under a tolerance. The larger goal is honest audit: deciding, from a finite registry whose expensive outcome is only selectively checked, whether further modelling effort could pay for itself.

## What they studied

A frozen real-valued score on a declared finite input alphabet (a partition of the inputs into states, or a table of input-by-proxy cells), a binary reference outcome, and a routinely recorded proxy whose accuracy is only partly known. The unit of analysis is the *gap between two rankings* - the frozen score's AUC versus the best attainable AUC - and the object being certified is an upper endpoint over the set of outcome tables compatible with the observed data. Empirical settings: a synthetic eight-state registry built from three sign-coded interaction features, the 2017-2018 NHANES public frame (six age-by-systolic states, HbA1c as reference outcome, a questionnaire response as proxy), and Census-Income 16-term frozen interaction scores under staged masking.

## How they did it

1. Decompose the gap into a sum over state pairs of a determinant term minus the frozen score's sign times that same term, so the gap is linear in the unknown positive masses; then reformulate with one coefficient per state so a ranking contrast becomes the inner product of a coefficient vector and the unknown class masses, normalised by prevalence times one minus prevalence.
2. For the registry design, convert the verified labels in each cell into a finite-sample interval on the number of true positives in that cell (two-sided inversion of the hypergeometric tails, error split across cells), then compute the *sharp* upper endpoint over all compatible tables by a greedy fill: sort cells by coefficient, fill from the most favourable cells first under the per-stratum totals, and evaluate the resulting piecewise-affine profile at its breakpoints and at the prevalence interval's endpoints. A vertex argument is given as a cheaper equivalent for pure cell boxes.
3. For independent case and control samples with confirmed labels, screen the candidate optimal orders with exact conditional tests and then bound the paired contrast with empirical Bernstein margins whose range and variance are computed from a total-variation radius between the empirical and population class distributions - so the same sample that screened the orders is also used for the bound, under a loss of alpha/5 plus further error allocation.
4. Plan the verification budget from an information-theoretic lower bound: two tables with the same ordinary data and the same proxy error margins differ only in how the error mass falls across cells, so the total relative entropy available to separate them is a sum over cells of the sample size times a binary KL divergence; an increase in ordinary sample size contributes zero. Allocation weights are derived from the contrast's Hoeffding radius, giving sample sizes proportional to the cell mass times the absolute coefficient raised to the two-thirds power, mixed with a proportional floor.
5. Repeat the argument for input-side information (a channel model relating the recorded input to a reference input), for one appended measurement, and for repeated looks, replacing the fixed-look bound with a likelihood-ratio confidence sequence that stays valid when later batches are chosen using earlier labels.
6. Run the validations: a clean-label audit with known population answers, masked NHANES panels with deliberately bad allocations, a paired two-table power study near the tolerance, a matched-cost study that charges pilot labels against the audit budget, exact small-table enumerations to check coverage, and a sequential masking study on Census interaction scores.

## What counts as an explanation here

A certified number plus the table that produced it: a one-sided upper bound on the remaining AUC, the compatible-table set that attains it, and a companion lower endpoint that says which tables still allow the opposite decision. The paper is explicit that the certificate is about the *declared information set* and the reference outcome - a finite partition of the inputs - rather than about an arbitrary scoring function on the raw inputs, and that a continuous-input result needs extra information about residual ordering inside the partition. It predicts nothing about any individual observation; it predicts what the data have not yet ruled out.

## How they judged success

Coverage of the bound (nominal 95 percent, checked by exact small-table enumeration and by Monte Carlo over 512 masked paths per panel), stopping power at a stated tolerance (how many of 512 trials certify under a table whose true gap is below the tolerance, and how many false stops occur under a table above it), median bound width by budget and by allocation rule, matched total-label cost including any pilot spent on planning, and exact two-table power ceilings computed by a likelihood-ratio ordering. Baselines: proportional, equal-cell and Neyman allocation; proxy-rate targeting without any pilot; cellwise versus joint confidence regions; cross-fit Wald intervals; interval-based AUC splits.

## What they found

- The certificate does not transfer from one population to another on its own terms: in the synthetic eight-state clean-label audit, two scores with the same ordering attain oracle AUC 0.80315, and the omitted-interaction challenge has headroom 0.06516 while the tie challenge has 0.01274. At 16,384 observations per class the screened directional certificate stops on 48.85% of trials and at 65,536 it stops in all 192 designated trials, while the separated endpoint certifies none.
- In the NHANES auscultatory panel at 70 percent verification, rank-contrast allocation gives a median bound of 0.00820 against 0.01515 for equal allocation, and the hybrid certifies stopping in 414 against 101 of 512 trials - but on the oscillometric panel equal allocation wins at the same budget (0.0065 with 489 stops under the hybrid against 0.0043 with 422 for contrast allocation).
- Near the tolerance, the two-table power is not a property of the allocation rule in isolation: at 70 percent verification, proportional and all-cells allocation never certify a true gain of 0.008984, whereas proxy targeting, target cells and rank contrast all stop on 512 of 512 paths - and across 128 independently redrawn planning pilots the same target-equal rule averages 90.6% with a 10th percentile of 35.5%, because a pilot that targets the wrong states leaves the decisive cells partly unverified.
- The cheapest planning information is often already paid for: targeting from the ordinary proxy rate selected exactly the same states as the best of 128 pilot draws and needed no reference labels at all, at 5,376 labels against 7,936 when a 2,560-label pilot is purchased; and in an exact worst-case analysis over small tables the direct procedure has *zero* worst-case stopping power at 22 of 24 labels where a randomized minimax rule reaches 0.080 - the certificate pays for its coverage in power.
- Some of the widest bounds are caused by outcome information that no amount of ordinary data can supply: with two fair bits and an XOR outcome, a frozen score on the recorded bits is optimal for every allowed error coupling, so the gap is exactly zero for every compatible table, even though the gap between the two marginal endpoints is 0.20 - and in a variant where every proxy error falls in a concordant cell rather than a discordant one, the same ordinary law yields headrooms of 0 and 0.20, separated only by reference checks in the discordant cells.
- One added measurement can be certified while the model built from it is not: adding a first auscultatory reading to age and first oscillometric pressure raises optimal AUC by 0.01628, but a frozen fitted score gains only 0.00216 over the best original-input ranking on that frame - and on 151 unused participants from the same survey wave the same frozen score *loses* 0.02801. At 2,084 verified labels, cell-equal quotas certify both the same-input decision and the added-information decision on all paths, whereas proportional quotas certify the first on zero paths and need 2,292 labels for both.
- Repeated looks are the honest version of a single look only if the sequence is time-uniform: a nominal 5 percent test used at 12 scheduled looks has an exact worst-case false-stop rate of 0.15456, a Bonferroni correction at the fixed looks brings it to 0.00902, and a likelihood-ratio confidence sequence to 0.00849 - while with outcome-adaptive quotas the sequence certifies 79 first stops by 70 percent verification against 2 for a batch-wise rule, at zero false stops on the above-threshold table.

## Limits and open problems they name

The certificate is conditional on a fixed released frame and on the declared partition; continuous inputs need residual-ordering information to extend to the original inputs; population generalisation under a complex survey design or a changing measurement protocol is stated as needing its own confidence region and is not supplied; the enumeration of candidate orders has factorial worst-case complexity, mitigated only by heuristic screening and an affine relaxation; and the paper notes in an appendix that without extra restrictions on the risk surface large audits may be genuinely necessary on large alphabets, giving a construction where every uniformly covering certificate must stay unresolved. Coverage statements are about the stated sampling design (independence of case and control samples in the clean experiments; uniform-without-replacement verification within cells in the registry experiments). The realized-gain numbers all come from one survey wave, and the authors flag the 151-person holdout as selected by measurement completeness.

## What we take from it

- **A certificate template for our own audits.** When we claim "no remaining headroom" for a readout - that no linear probe, direction or feature dictionary on the same recorded activations can do better - write the claim as a one-sided bound over the set of compatible explanations, print the compatible set that attains the endpoint, and print the companion lower endpoint that shows which tables still permit the opposite decision. That pair, not a point estimate, is what a stopping decision needs.
- **A blunt warning about where headroom can hide.** The XOR construction says headroom can live entirely in an outcome mechanism the ordinary data cannot see, and can be zero on every compatible table while the marginal bounds disagree by 0.20. Any of our "same information" claims should name which mechanism they assume, and any bound from marginals alone should be checked against a construction where all the hidden error sits in one cell type.
- **Allocation by the two-thirds rule.** When we decide how many prompts, ablations or conditions to spend where, the derivation here (worst-case Hoeffding radius of a linear contrast, minimised under a total budget) gives quotas proportional to cell mass times the coefficient to the two-thirds power, with a proportional floor. That is a concrete, derived alternative to spending evenly or by prevalence.
- **Budget planning is frequently free.** The proxy-rate target matched the best of 128 paid pilots and needed no labels. Before buying planning data, check whether an existing cheap statistic already identifies the decisive strata.
- **Coverage costs power, and the cost should be printed.** The exact worst-case analysis where a direct rule has zero power and a randomized minimax rule has 0.080 at the same budget is the kind of number to publish beside any "conservative" procedure of ours.
- **WARN: this is a statistics paper about audits, not about networks.** No weight, activation, head or feature of any model is inspected anywhere; the unit is a frozen score on a finite alphabet. It transfers as an instrument design and as a set of warnings about certificates, not as a result about how a network computes.

## Tags

unit: whole-model
form: probe
method: other
eval: benchmark
goal: evaluation-of-methods
