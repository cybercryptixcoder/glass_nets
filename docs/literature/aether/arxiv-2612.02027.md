# Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees

- **Key:** arxiv-2612.02027
- **Authors / organisation:** Xueyang Li, Naihao Xu, Gelei Xu, Ching-Hao Chiu, Kun Huang, Danny Z. Chen, Yiyu Shi (University of Notre Dame; Indiana University School of Medicine)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02027
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Cascaded serving starts a query at a cheap model and escalates only when escalation is worth it, so the thing to minimise is the whole path's cumulative cost, not any single call. Existing cascade routers optimise a soft quality-versus-cost trade-off with no deployment guarantee, while the statistical risk-control literature certifies a fixed accept/reject family and treats cost afterwards. The authors want both at once: minimise expected trajectory cost subject to an upper bound on selective risk and a floor on how much the system may automate, with the pair of constraints holding in finite samples. The paper's premise is that a commit decision should depend not only on how risky the current answer is but also on whether any legal continuation is cheap enough to be worth trying.

## What they studied

A finite portfolio of four models - Llama-3.2-3B, Qwen3-14B, Llama-3.3-70B and GPT-5.4 - arranged two ways: a fixed chain, and a skip-connected DAG in which every model has an edge to every later one. Outputs are generated once for every query-model pair and cached, so all methods route over identical answers, confidences and correctness labels and differ only in the path they choose. Benchmarks are MMLU (13,936 deduplicated questions, exact option-letter match) and HotpotQA (14,000 training-split examples, normalised exact match). The unit of analysis is a routing policy: a deterministic map from the post-call state (query, models called so far, their outputs) to commit, defer, or invoke a named successor.

## How they did it

The deployment problem is written as a constrained expected-cost minimisation over path-legal deterministic policies, with the two constraints rewritten as expectations of an automated indicator: the risk constraint becomes an expectation of the automated indicator times error minus the target, the coverage constraint an expectation of the target minus the same indicator. Two nonnegative shadow prices weight those expectations, and because the model graph is acyclic the Lagrangian Bellman recursion can be fitted in reverse topological order: a calibrated commit-risk model estimates the probability the current answer is wrong, and separate regressors estimate the expected downstream cost-to-go of invoking each legal successor. For a given price pair the policy is the argmin of three action values - commit, defer at the human cost, or pay the successor's call cost plus its continuation value. Candidate policies are produced not by a fixed grid over the price plane but adaptively: a coverage-price ladder is fixed and each rung's risk price is bracketed and bisected on a held-out half of the fitting split until it straddles the admission boundary, with extra probes placed just below the best boundary point. The retained price set is frozen, every policy in it refitted on the whole fitting split, and the class then treated as finite. Data are split four ways - fit, select, certify, test - and each is opened strictly in that order.

## What counts as an explanation here

A replacement-model policy plus a certificate. The policy is a complete deterministic control rule for the whole graph, and the understanding it encodes is quantitative: which successor at which risk level is worth its price, and where the commit-continue-defer boundaries sit in the (commit-risk, continuation-benefit) plane. A structural theorem separates the fitted policy into thresholds under single-crossing conditions, but the deployment claim rests on something separate from the model being right: the certificate. It is partial by construction - a guarantee about two population quantities of one selected policy, not about the policy class, not about the gap to the continuous price family, and nothing to say about which internal computation produced the risk estimate.

## How they judged success

Two paired quantities per operating point: certified trajectory cost and certification rate. Selection uses one-sided Clopper-Pearson intervals computed on the selection split, with a candidate-specific admission buffer that adds a scaled uncertainty margin, capped at a fraction of the risk budget; exact empirical cost minimisation then picks one policy from the admitted set. The chosen policy and its split of the confidence budget are frozen, and then evaluated once on the certification split, which is never reused: a certificate is returned only if the upper confidence bound on selective risk is at or below the target and the lower bound on coverage at or above its floor. The guarantee is a one-sided statement about the probability of returning a certified but invalid policy, bounded by the total confidence-failure budget. Cost comparisons are run on cells where both the system and the baseline certified, are aggregated as a seed-balanced mean of per-cell ratios with seed as the unit of inference, and are tested with exact two-sided sign-flip tests over twenty seeds. The grid is 192 operating points - eight risk targets, three coverage floors, eight human-cost multipliers - times twenty seeds.

## What they found

Paired cost is lower than every nonempty comparator in every dataset-topology comparison, by an aggregate 7.7 to 78.6 percent on co-certified cells, and the certified operating region does not shrink to buy it: on MMLU the certification rate exceeds that of ten of the fifteen comparator-topology pairs and trails in the other five by only 0.1 to 4.1 percentage points; on HotpotQA it is the highest at 24.7 percent. At the representative operating point it certifies in all twenty seeds and costs 22.2 on MMLU and 34.8 on HotpotQA in the skip-connected graph, against 30.8 and 35.1 in the fixed chain. Skip connectivity is worth nothing on HotpotQA under its own cost ledger (35.1 down to 34.8) because the terminal model tops out at 82.8 percent exact match and the mid-tier model is cheap relative to GPT there; a within-benchmark counterfactual that changes only the 70B-to-GPT cost ratio moves the DAG advantage monotonically from 0.64 percent to 10.71 percent at the MMLU ratio, against a 12.61 percent advantage observed on MMLU itself. The ablations rank the components: dropping continuation-aware control costs 29.5 to 43.8 percent in paired cost and 3.4 to 13.2 points of certification, adaptive boundary placement is worth 12.9 to 15.4 percent at essentially unchanged certification, and removing the admission buffer selects cheaper policies while losing 8.6 to 21.4 points of certification - a trade, not a dominated component.

## Limits and open problems they name

The cost theorem bounds estimation error inside the frozen finite class and says nothing about the representation gap to the continuous price family or to arbitrary path-legal policies. The structural theorem needs single-crossing conditions and is explicitly not a finite-sample safety claim. The certificate covers only one policy, is one-sided, and does not survive distribution shift between certification and deployment; a failed certification cannot be retried on the same sample. Model-call and deferral cost only: router inference, fitting and generation are excluded uniformly across methods. HotpotQA's certifiable region is narrow, and no method certifies there at risk targets at or below ten percent under a seventy-percent coverage floor.

## What we take from it

- **The split discipline is the reusable part.** Fit, select, certify, evaluate, opened in that order, with the selected object frozen before the next split is touched and no fallback allowed on the sample that failed. That is the cheapest honest way to put a coverage statement on a per-input decision, and it is exactly what our gap (a) check should inherit when we claim a pre-intervention quantity predicts an intervention.
- **Selection optimism has a price and it can be measured.** The admission buffer is a knob that trades paired cost for the probability of surviving independent certification, and the ablation prints both columns. Any selection we do from a candidate class should report the same trade rather than only the post-selection number.
- **The counterfactual is the sharpest experiment in the paper:** hold every output fixed and change one cost, and the effect on the conclusion is isolated from every confound in the benchmark. When we want to know whether a claimed mechanism depends on a ledger, a task or a setting rather than on the model, this is the form of the test.
- **A warning about the ceiling:** where the terminal model's accuracy caps the certifiable region, no router can certify, and the paper's numbers there are about the ceiling, not about routing. The cheaper representation of that fact is a pre-computed attainable region, like the reachable-set bound an earlier entry derived from hop count.
- **No weights, no units, no mechanism.** The risk estimate is a fitted logistic regression on path-legal features and the paper never opens it, so what it certifies is a number about a pipeline, not a claim about what any model computes. Its value to us is the certification form.

## Tags

unit: whole-model
form: replacement-model
method: other
eval: prediction/simulation
goal: control/editing
