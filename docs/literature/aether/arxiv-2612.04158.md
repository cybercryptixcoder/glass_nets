# Plan Where You Land: Closed-Loop Adaptation for Hierarchical World Models

- **Key:** arxiv-2612.04158
- **Authors / organisation:** Jinhao Li, Xinche Zhang, Shanghong Xie, Annan Wang, Zirong Ma, Zhiyuan Ma, Yixuan Liu, Zhongye Xia, Tianlin Huo, Sen Song, Xueqiao Han; Shenyuan Robotics, Tsinghua University, Peking University
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04158
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Hierarchical latent world models plan by having a high level propose subgoals that a low level pursues, but the high level is fitted offline on demonstrations, so it models where the *demonstrator* went rather than where the *agent's own controller* actually ends up. The authors call the resulting shortfall the competence gap and argue it is not a tuning problem: it is a property of the pair (planner, model) that the training data cannot see. Their goal is to close it without retraining the hierarchy, using only what the agent logs while it practises, and — the part that matters most for us — to decide *which* level's model should be updated from a quantity the planner already computes, before any update is tried. The larger aim is a general account of what a "model of a system" gets wrong when the system includes the controller that consumes the model.

## What they studied

Two families of hierarchical world models in simulation: HWM-style hierarchies built on LeWM (shared latent space, CEM planners, segments of 25 steps) and the released H-JEPA checkpoints (separate latent per level, gradient-based planning, segments of 10 steps), plus released HWM checkpoints, at two and three levels. Domains: Push-T, OGBench Cube, TwoRoom (development), OGBench Scene and PointMaze (held out), FourRoom, AntMaze. The unit of analysis is a *segment*: a subgoal command, the low-level planner's predicted terminal latent, the actual landing, and the executed actions.

## How they did it

They formalise the executed segment as an option model — the distribution of landings induced by the low-level MPC on a declared command — and prove that once the controller's chosen actions leave the support of the demonstration data, two different dynamics can induce identical data yet different landing means, so no estimator fitted to demonstrations can identify the landing (Proposition 1). A second proposition bounds planning cost by the landing model's error only on the state-command pairs that rollouts actually query. They then let the agent practise a few hundred episodes on training tasks, log (start, command, predicted terminal, real landing, actions) per segment, and fit a small residual MLP on top of the identity — "the agent lands where you aimed" — so an untrained correction is exactly the old assumption. The high level then plans through this landing model instead of the offline predictor, while the offline predictor and the encoder stay frozen. For adaptation they read the failure type off the same segment: planned shortfall (predicted terminal vs command) against model error (real landing vs predicted terminal); by the triangle inequality the larger one accounts for at least half of the miss, so a miss dominated by the planned shortfall is "competence" (fix the high level's model of the agent) and a miss dominated by model error is "dynamics" (adapt the low level). Shares of the two across a round gate which level gets refit, and the refitted planner collects the next round.

## What counts as an explanation here

Not an internals reading: a **replacement sub-model at a specific interface** (world-plus-my-controller, as the high level's transition function) plus a **per-failure attribution label** whose justification is a triangle-inequality bound and whose validity is an unobserved distinction (it is a heuristic for "is this subgoal reachable at all", which they say plainly). It is meant to be predictive and is used predictively — the routing decision is made before any update is evaluated — not complete, and it says nothing about what is inside the frozen models.

## How they judged success

Task success on held-out tasks (250 per goal offset for the LeWM family, 100 for released checkpoints), averaged over three high seeds or checkpoints, paired permutation tests over tasks at p < 0.05, bootstrap confidence intervals, and confounded by a deliberately asymmetric control set: a landing model trained on 100k demonstrator transitions, a miss penalty, a relabelled high level, and a test-time-compute-free low-level-only adaptation on the same practice budget. The decisive check is two held-out domains on which every hyperparameter and threshold had already been fixed, where the attribution rule had to *predict* which of two updates would help before either was run. They also rebuilt the whole LeWM pipeline on a second server as an independent replication.

## What they found

The gap is real and large: the high level's subgoal misses where the agent actually lands by 2.3× to 210× its error on held-out demonstrator transitions, and on Cube, Scene and PointMaze the subgoal predicts the landing worse than assuming the agent does not move at all; a landing model fit on 100k demonstrator pairs leaves the LeWM landing error unchanged, while a few hundred practice episodes cut it in every domain (Push-T 80.7→54.5, PointMaze 271→106). Planning through the practice-fitted model beats both alternatives predicted by their undershoot model: it commands subgoals 47% farther and makes 32% more progress per segment, whereas the miss penalty commands shorter subgoals and lowers success, and relabelling makes the high level predict the landing and then command it, so it falls short again. On the two held-out domains the routing rule picked opposite levels and was right both times: Scene (about 2% competence failures → update low level only) 28%→38% while the landing model does nothing; PointMaze (about three quarters competence failures → update high level only) 9%→47%, and 61% after a second round. The independent rebuild lifts success in all five LeWM domains by 14.9 points on average, and LAPA beats low-level adaptation alone on the same practice budget by 9.8 points, concentrated where competence failures dominate.

## Limits and open problems they name

Simulation only, planning-based low levels; a learned low-level policy would need a model of its outcome for the attribution to transfer. The landing model cannot help when the low level makes no progress at all (Cube before adaptation), and practice cannot repair a world model that is far too weak (they report LIBERO-Goal as a domain where no planner works well enough to compare). Attribution is a proxy for an unobserved reachability distinction and is validated by intervention rather than by proof; the cross term between planned shortfall and model error is never removed. With three levels, re-collecting practice added nothing measurable over refitting on round-one data. On hardware, practice needs resets and supervision.

## What we take from it

Three things. **(a) A framing:** a model of a system that *contains* the consumer of the model is a different object from a model of the system, and the difference is exactly the part that offline data cannot identify — the formal reason a probe or surrogate fitted to a frozen network's outputs on its *native* distribution will not predict it under a controller that steers somewhere else. **(b) An attribution measure we can steal:** two pre-existing residuals whose larger one provably accounts for at least half the miss, used to route an update between components, and scored by whether the routing prediction held on domains frozen before the update was evaluated. **(c) A warning about the control that removes the effect:** their landing model's gain disappears entirely if it is trained on data from the old controller, so *more data at the same distribution is not the same experiment as data from the new one* — the same trap we face when a probe is refit on more unperturbed samples.

## Tags

unit: whole-model
form: replacement-model
method: feedback-loop, ablation, other
eval: downstream-task, prediction/simulation, ablation
goal: understanding, control/editing
