# Dynamic Subsidy Allocation with Budget-Feasible Stochastic Policies and Reliable Reinforcement Learning

- **Key:** arxiv-2612.03654
- **Authors / organisation:** Qianglin Wen (Yunnan University); Xiangkun Wu (Zhejiang University); Ting Li (Shanghai University of Finance and Economics); Niansheng Tang (Yunnan University); Chengchun Shi; Yingying Zhang (Shanghai University of Finance and Economics); Hongtu Zhu
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03654
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

A ride-hailing platform has one pot of subsidy money to spread over several cities and several decision periods. Spending now leaves less for later, and a city's response to money is only observed through noisy logs, so a policy learned from those logs may happily recommend spending patterns nobody has ever tried. Their goal is a policy that can never propose an unaffordable allocation, and whose ranking of allocations is safe against the simulator having guessed wrong. The larger aim is to make offline policy learning trustworthy enough to deploy when large-scale online experiments are too expensive to run.

## What they studied

A seven-author industry-adjacent study of continuous-action reinforcement learning under a shared, state-dependent budget. The unit of analysis is the **policy's action distribution** — specifically how an action vector of city-by-city spending is decomposed into internal parts before it is sampled. Models are small neural actor-critic networks (a few million parameters at the largest city count tested) with a learned response simulator and a bootstrap ensemble; the real systems under study are three benchmark environments of 2, 3 and 6 cities, over 6, 12 and 20 decision periods.

## How they did it

They write each feasible allocation as a scalar spending fraction times a vector of city shares times the money still on hand, so that any draw from the policy is affordable by construction. A Beta distribution produces the fraction and a Dirichlet distribution produces the shares, drawn independently given the state. They prove this factor map covers the whole feasible set exactly, and that the more obvious single Dirichlet over cities-plus-reserve is a restricted special case of it. They then fit a learned simulator to historical logs — a predictor of market response plus whole-day residual paths sampled from the log — attach an uncertainty score from a bootstrap ensemble to every predicted transition, subtract a penalty proportional to that score during simulated training, and alternate simulated training with small batches of new real observations, refitting the simulator each round. Baselines include demand-supply-gap pacing, uniform pacing, a one-step predict-then-optimize comparator, and several constrained and offline RL methods that enforce the budget by projection or by a learned multiplier.

## What counts as an explanation here

Not an explanation of a mechanism at all — the paper's "understanding" is **structural, in the distributional sense**: a theorem that the policy's support is exactly the feasible set, a theorem that one parameterisation is nested inside another, and a theorem that a projected Gaussian lands on the edge of the feasible region with positive probability. It is a construction argued for by its consequences, not a description of what the network represents. It is partial: it says nothing about why a particular city gets its share.

## How they judged success

Episode net return, averaged over two thousand simulated target episodes, against operational heuristics, a decision-focused comparator, and five other RL baselines, with means and standard deviations over five training seeds. Ablations varied the pessimism weight over five values, removed real-data replay, and swapped in four alternative actor parameterisations trained on identical episodes. A one-step regret bound gives a certificate that a chosen allocation beats a reference allocation when the candidate's lower confidence bound exceeds the reference's upper bound.

## What they found

The factorised actor has the highest mean return in most of the five benchmark settings, and on the benchmark it does not win it loses narrowly to a TD3 variant that enforces the budget with a softmax over cities plus an explicit reserve. In the head-to-head actor comparison, separating the spending-share concentration from the city-share concentrations produced a higher final-round mean than every fused-parameterisation counterpart across all five seed pairs. Pessimism is not uniformly helpful: at three of four nonzero penalty weights the no-pessimism variant leads in one of the first two rounds, but every nonzero weight wins in the final round, and only one weight wins in all three rounds. Real-data replay helps most early (gaps of many return points in the first round) and much less at the end (a fraction of a point). Performance gains over the TD3 baseline shrink as the city count grows: comfortably positive at six cities, essentially zero at twelve, and small but positive again at twenty-four and forty-eight.

## Limits and open problems they name

The two semi-real benchmarks contain no subsidy variation at all — the response to money is inserted by the authors, so the benchmarks test optimiser logic rather than a real market. The theoretical appendix explicitly states that it does **not** establish convergence or reward optimality for the neural policy; the regret bound requires a confidence envelope valid at every feasible action and a known reward range, and the authors say outright that their bootstrap disagreement score does not supply one. The comparisons are over five seeds in small environments, with two to three runs per city count in the scaling table. Live-market validation is named as future work.

## What we take from it

Three reusable pieces. **First, a construction that makes a constraint structural and then measures how much the structure bought:** the paper does not only claim feasibility, it compares the structural actor against several actors that enforce the same constraint post hoc and reports where the structural one wins. This is the comparison we should run for any representation we impose on an internal quantity — a probe constrained to a simplex, to a sparse code, to an orthogonal basis — reporting not just that it works but against an unconstrained proposal projected onto the same set. **Second, the nesting result as a diagnostic:** showing that a natural single-distribution parameterisation is a strict subset of the factored one, with an explicit identification of which parameter gets tied, is the cleanest way to say what a factorisation adds that a fused parameter cannot express. Applied to us: when we claim two internal quantities are separable, the sharp claim is that the fused model is the factored one with a particular parameter tied, and that the factorisation has learned the untied value. **Third, the honesty about a pessimism penalty that is not a certificate** — the empirical penalty is shown to help only at the end of training and the appendix refuses to call it a bound. That is a useful precedent for how we report uncertainty surrogates: show the direction of the effect, and state explicitly that the surrogate is not the certificate the theory requires.

## Tags

unit: whole-model
form: program
method: other
eval: benchmark
goal: control/editing
