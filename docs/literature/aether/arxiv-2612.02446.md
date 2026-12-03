# WASD: Writing Agents Steer Dreams

- **Key:** arxiv-2612.02446
- **Authors / organisation:** Xi Lin, Zhixu Li, Wenqian Zhang, Zhenghao Ni, Dayong Fang, Jiachen Li (equal contribution among the first three, order randomised; work done at the Trustworthy Autonomous Systems Laboratory) — Georgia Institute of Technology, University of California, Riverside, University of Toronto, University of Michigan, Ann Arbor
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02446
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

A general-purpose agent reasons well but answers too slowly to sit inside a control loop; a robot policy runs at the control rate but falls apart in states it never saw, which is exactly the state a robot is in after a failed grasp. The usual way to join them is either to make the slow agent drive the arm directly or to fine-tune the policy on corrective data, and both are expensive. They want a cheap **interface**: a way for the slow reasoner to change what the fast policy does *without* retraining it and *without* being queried every step. Their bet is that the right place to write the correction is not the instruction and not the action, but the policy's own **imagined future**, which the policy already generates and already acts on.

## What they studied

Two world-action models — OpenWAM and Cosmos — which jointly denoise future video latents and action chunks, on LIBERO-Recover, a manipulation benchmark where every episode starts from a saved failure state; plus a post-trained variant of OpenWAM and a real Franka Research 3 arm. The unit of analysis is not a neuron or a head: it is the **future latent slot** of a diffusion-style generator and the **action chunk** conditioned on it. The agent doing the steering is a general reasoning model (GPT-6, high reasoning effort).

## How they did it

The agent is allowed read and write access to the model's imagined future and nothing else — weights stay frozen. (1) It renders a corrected future as a small set of images: a *route*, a few image-space waypoints for the gripper with heights, or a *stop-and-close* on a point the model itself predicted. (2) Those frames pass through the WAM's own video encoder, and the resulting latents are **pinned** into two future latent slots during every one of the ten denoising steps, so the action chunk is generated conditioned on the written future. (3) The agent is consulted at exactly two moments — before the first action, while the robot is still, and at a *failure stop*, detected from finger position alone (both fingers at the closed limit and barely moving) — and the robot waits for it only there. Between those moments the agent may read in the background, and an edit made that way is applied at the next chunk boundary, re-anchored to the current hand pose. (4) A variant post-trains the WAM on its own guided successes and on agent-written skill-code rollouts, mixes those with official demonstrations, weight-averages the new checkpoint back toward the released one, and installs a **per-task gate** that keeps runtime guidance only where it still helped on a small calibration split.

## What counts as an explanation here

Not an explanation of the network at all — a **steering interface** and, inside it, a small causal measurement: which input group actually moves the action chunk. The authors replace one group of the WAM's inputs at a time with values taken from a different state and record how much the predicted action chunk changes. The imagined future accounts for 35 percent of that change, the current images 40, proprioception 14, and language 11. That is a causal decomposition of the model's inputs, partial by construction, and it is used exactly as a pricing argument: the interface with the most leverage is the one to write into.

## How they judged success

Recovery success rate on the benchmark's three suites and overall, in percentage points against the bundled reference, with exact two-sided sign tests over the episodes on which two methods disagree, plus 95 percent intervals from 10,000 bootstrap draws that resample whole episode starts (the ten trials of one start are correlated, and the authors say so). Controls: an **oracle** that pins ground-truth demonstration images through the identical interface throughout execution; three agent-centric systems under the same inference budget (a harness over the policy, the agent as policy, a policy given ground-truth subtask text); six robot foundation models as reported by the benchmark; and, in the ablation, a text-channel variant that keeps every agent decision identical and changes only where the correction is written. Ablations are on paired episodes with Holm correction, and the retention of standard (non-failure) task skills is measured on separate suites.

## What they found

On OpenWAM, steering raises recovery from 52.2 to 67.0 percent (interval 12.5 to 17.3 points) and on Cosmos from 42.7 to 61.4 (15.1 to 22.4), with the same agent and only an adapter for the chunk length. It ties the oracle on OpenWAM (66.4; p = 0.44) at a median 30.2k tokens per episode, about 43 and 333 times fewer than the two agent-centric baselines (1.30M and 10.06M), which score 47.3 and 23.5. A median episode receives exactly one rewrite; two thirds of recovered episodes need one, and 81.3 percent receive at most one after execution starts. Timing is where most of the gain is: intervening only at the start adds 5.0 points over never intervening, adding the failure-triggered stop takes the total to 31.0 (79.3 percent on the two tasks tested), while intervening before every gripper close or at every chunk adds only 4.3 and 6.0 more at two to five extra stops per successful episode. The ablation's two largest drops are the channel swap to text (a drop of 15.3 points) and letting execution continue while the agent reasons (13.7), then writing no routes (12.1); the four refinements to individual edits each change fewer than twenty outcomes and are not significant. Even the oracle leaves the Goal suite at 36.4 percent — plans right, skills missing — and post-training on self-generated data lifts the combined system to 71.8, against 50.1 for naive post-training on the benchmark's own released recovery demonstrations, while keeping standard-task skills (88.0 on Goal, against 72.0 for the naive baseline). On the real arm, 9 of 60 trials become 48 of 60.

## Limits and open problems they name

Guidance alone cannot teach a skill the policy never had, which is why the second stage exists; the task gate only pays off once the policy can recover on its own (applied to the un-post-trained models it *lost* 66 and 19 successes against guiding every task, because on a small calibration split the per-task choice is noise). Runs on different machines are not bit-identical: moving a configuration flipped 13 to 15 percent of individual outcomes while totals stayed put (204 against 198 successes, p = 0.46), so per-episode claims from a single machine carry more weight than they look like they do. The gate is calibrated per task, never per episode, and the authors leave distilling the rewritten imagination into the policy itself to future work. Only two WAMs were tried; both were small enough to have a video branch whose latents can be pinned.

## What we take from it

Three things, one of them sharp. **(a) A causal input-attribution measurement that costs one sweep and no retraining** — replace one input group at a time with values from another state and score the change in the output the model then acts on; this is the cheapest form of "which input does the network actually use" the folder has seen, and it is measured on the object we care about (the action) rather than on a proxy. **(b) Write into an existing intermediate the network already denoises, not into its input** — an interface expressed in the model's own representation is followed more closely than an equivalent correction in language, and the ablation is the evidence (a 15.3-point drop with every agent decision held fixed). **(c) An ablation format**: hold the expensive component's decisions fixed by replaying cached answers, change the channel, and re-run the same paired episodes — the drop is then attributable to the channel and nothing else.

## Tags

unit: whole-model
form: steering
method: patching
eval: ablation
goal: control/editing
