# RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

- **Key:** arxiv-2612.06002
- **Authors / organisation:** Wenhao Lu, Josua Spisak, Jae Hee Lee, Stefan Wermter; University of Hamburg (Knowledge Technology group)
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.06002
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Reinforcement learning against a checker that can grade outcomes raises benchmark scores, and those scores are routinely read as evidence that the model's reasoning also got better. The authors point out that this inference is untested for agents that act over many turns, where the written reasoning has to function as a running account of an unfolding situation — what was seen, why the last move was taken, what the state now is. Such accounts are increasingly consumed by auditors and oversight tools, so their accuracy matters independently of whether the episode succeeded. The paper asks a question of measurement rather than of capability: does the trace stay trustworthy as training proceeds and as an episode lengthens, and does winning more reliably mean reasoning more reliably?

## What they studied

Five agents trained with multi-turn RLVR from one model family: Qwen2.5-Instruct at 3B and 7B as text agents, and Qwen2.5-VL-3B-Instruct as a visual agent, run in four environments — ALFWorld and ScienceWorld for text, Sokoban and a first-person 3D object-search Navigation task for vision. The unit of analysis is not a weight or a neuron but a **turn**: an observation, a visible reflection, a parsed executable action, and a scalar reward, with trajectories being sequences of turns. They also log coarse internal diagnostics — token entropy over functional token groups (prompt, trace, action, image) and attention mass between those groups — which is the only place the paper touches model internals.

## How they did it

At a series of evaluation checkpoints during PPO-based training they collect validation trajectories and record outcome, per-turn trace and action. Each turn is scored by a prompted judge model on three binary rubrics that map onto the agent loop: **observation grounding** (does the reflection agree with the current observation), **action coherence** (does the chosen action follow from the reflection), and **temporal consistency** (does the reflection revise its stated task-state beliefs against recent history rather than repeating contradicted ones). Trajectory reliability for a rubric is the mean of its per-turn labels. The central statistic is a *within-checkpoint* association: a Spearman correlation between the success measure and rubric score computed across trajectories produced by one snapshot, which is then rank-partialled against trajectory length because length drives both outcome and judged reliability. They cross-check with a between-checkpoint correlation of checkpoint means, a high-versus-low performance split with a length-controlled gap, a per-trajectory trend of reliability against turn position, and an early-window-versus-late-window gap tracked across training. A separate naming of failure patterns is done by a deterministic rule-based tagger applied to the judged turns, not by fresh annotation. The judge itself is validated against human double-labelling with reported κ.

## What counts as an explanation here

Not an explanation of a network. It is a **measurement and attribution construct**: a three-way decomposition of "trace reliability", defined so that each component can be scored independently, plus a set of estimands that separate levels of analysis (checkpoint means, pooled trajectories, within-checkpoint trajectories, individual turns). The point is that attribution changes with the level: the same two quantities can move together across checkpoints and be nearly unrelated *within* one. The internal features are treated as diagnostic correlates, never as the mechanism.

## How they judged success

Agreement with human annotation for the judge (raw agreement and Cohen's κ per rubric and environment, with positive-class rates so that imbalanced cells are not read off raw agreement alone); evidence that the three rubrics are not redundant (the rubric that leads turn-wise decay, and the rubric that survives length partialling, differ by agent); and robustness checks — partialling on trajectory length, residualising on training step, dropping the trivially-scorable first turn for the temporal rubric, and a sentence-level audit of degenerate traces that earn grounding credit without making a checkable claim about the scene.

## What they found

Task success improves dramatically — in one run mean cumulative reward climbs from a deficit to a large positive, and ALFWorld success goes from under a tenth to the mid-eighties per cent. Average reliability also tends to rise, but non-monotonically: it climbs early and then plateaus, sags, or partly recovers, and which rubric is weakest depends on modality — temporal consistency for the long text agents, grounding for the vision agents. The headline dissociation is at the trajectory level: once trajectory length is partialled out, the within-checkpoint correlation between performance and each rubric collapses to near zero and wobbles in sign across checkpoints. Concretely, controlling for length cuts one action-coherence correlation from a moderate positive to a small one and a grounding correlation by roughly two thirds. Stratifying each checkpoint into high- and low-performing groups gives overlapping distributions, a composite gap of about a tenth of a point, and a chance that a random high performer is more reliable only slightly above a coin flip. Reliability also declines with turn position for all agents, led by temporal consistency in long text tasks and by the task-critical local signal in the vision tasks, and this decline is concentrated in late turns while early turns stay high.

## Limits and open problems they name

The rubrics score how useful an emitted trace is for an overseer, explicitly not whether it faithfully exposes the computation that determined behaviour — the authors state they cannot establish process faithfulness and design around that. Each dimension is a binary per-turn call averaged into a trajectory, which hides severity and consequential single failures; the labels come from one prompted judge whose bias may ride on the prompt and rubric wording. Five runs from one model family, one RL framework, one prompting scaffold, the 7B scale tested in only one environment, and no seed-level variance due to compute limits. The internal-feature results are associations, not causal mechanisms and not validated deployment-time monitors. In preliminary reward-shaping they tried, agents learned wording that satisfied the judge without improved state tracking.

## What we take from it

Two instruments. First, the **level-of-analysis discipline**: an association measured between checkpoints can be entirely explained by a shared monotone trend, and the same pair of quantities can be uncoupled or sign-flipped when measured within a single snapshot. For our program this is a direct warning about any claim of the form "as this quantity rises, that quantity rises" — a probe's correlation with a capability computed across training checkpoints, or across a grid of models, is not evidence that the two are linked at a fixed model. The fix they use is cheap and general: rank-partial the confounding variable and report both numbers in the same cell. Second, the **covariate audit**: the dominant covariate here is trajectory length, which correlates strongly and oppositely with both outcome and judged reliability, and silently manufactures a positive raw association that shrinks toward zero once it is removed. The same trap exists in any of our per-item metrics where the item's length, difficulty, or number of candidate tokens co-varies with both sides of the comparison. Third, a **negative result we should expect**: attention mass allocated to the relevant input rose with training and with turn number while judged quality fell, and the mass plateaued once the history window filled while reliability kept declining — a clean case where a coarse routing statistic moves with a change and does not cause it. That is the local version of the folder's recurring lesson that attention is a budget, not a signal or a certificate.

## Tags

unit: whole-model
form: probe
method: probing
eval: benchmark
goal: evaluation-of-methods
