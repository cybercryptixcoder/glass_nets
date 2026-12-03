# DoomShift: How Much Adaptation Do World Models Need Under Domain Shift?

- **Key:** arxiv-2612.04225
- **Authors / organisation:** Rohan Nagabhirava, Keerthana Chirumamilla, Changliu Liu; Carnegie Mellon University
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04225
- **Kind:** paper (benchmark)
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Learned world models are scored almost entirely on held-out rollouts from the environment they were trained on, so almost nothing is known about what happens when the same system meets a slightly different environment. The authors want to ask that question with one variable isolated: keep the physics, the engine and the controls byte-identical, and change only the surroundings. If a model is a faithful simulator of dynamics, a new scene should cost it nothing on the dynamics and something on the pictures. Quantifying both halves — what breaks and what it costs to repair — is meant to tell a deploying agent how much of its world model still holds in a new room and what the fix costs in episodes and updates.

## What they studied
Three pretrained diffusion image backbones turned into next-frame world models: an SD 1.4 U-Net (860M), PixArt-α (628M) and SD 3.5 Medium (2.27B), all trained under one shared recipe on Doom screenshots plus recorded button presses. The unit of analysis is the **whole model's output frame** — one tic of 1/35 s at 320×240 — not any internal unit, head or feature. Data is Doom deathmatch play by the Arnold agent through ViZDoom across 17 maps that share one engine and differ only in layout, textures and lighting.

## How they did it
Four maps were the training set (500 episodes each, 25 validation episodes each) and the other thirteen were never trained on. For each unseen map they recorded 24 fresh episodes, trained an adapter on eight, and scored on eight held-out ones. Every backbone got 32 context tics, v-prediction, context-noise augmentation with the corruption level bucketed into ten bins, 200k pretraining updates at batch size 32, and 10-step DDIM sampling. Evaluation crops the world rows of the frame, dropping the HUD. Three measures: scene PSNR, LPIPS, and a **turn-response** score built by predicting the same window twice under the same noise with the turn direction flipped, then checking that the estimated horizontal image shift reverses; the shift is a sub-pixel peak of a normalised cross-correlation, and the ceiling for the score is fixed at 0.885 by how often the recorded turn actually moved the view measurably. Adaptation is rank-16 LoRA on every attention projection plus full training of the newly added action MLP, input projection and noise-bucket embedding, scored at ten update counts from 0 to 8k. A full U-Net fine-tune is the baseline. A decoder is fine-tuned once on training maps and then frozen, so no unseen-map frame ever enters the decoder.

## What counts as an explanation here
No explanation of the network at all. The paper is a **decomposition of a behaviour change into two measured parts** — the response to controls and the appearance of the scene — and the claim that the first transfers and the second does not. It is an accounting statement about an output, not a mechanism: nothing here says which weights, units or directions carry the dynamics, and nothing predicts per map before adaptation which map will break.

## How they judged success
Scene PSNR against the raw frame, LPIPS for perceptual quality, and the turn-response fraction for control. The central derived quantity is a **recovered fraction**: (score after adaptation − zero-shot score) / (training-map score − zero-shot score), reported as a median over maps, defined separately for PSNR and LPIPS and allowed to exceed 100% on maps that end above the training level. Map difficulty is a tercile split of the U-Net's zero-shot LPIPS, so the difficulty axis is chosen by one model's own error. Controls: three architectures and model scales; a full fine-tune at the same episode count; a second training seed; a learning-rate sweep; a decoder-reconstruction ceiling; a HUD-versus-scene split; a per-map table with the update count at which each map halves its LPIPS rise.

## What they found
On unseen maps all three backbones keep their turn-response (0.79–0.81 against 0.84–0.86 on training maps) while scene PSNR falls by 2.8–3.3 dB and LPIPS roughly doubles; every unseen map has worse LPIPS than every training map. Four thousand adapter updates on eight episodes — about 2% of the pretraining updates and roughly 1% of its compute — recover 72–76% of the LPIPS rise and about half of the lost PSNR, and half of the LPIPS rise comes back within a median of 150–250 updates on most maps. Full fine-tuning recovers more (88% of the LPIPS rise) at 205× the trainable parameters, a 48 GB instead of a 16 GB GPU, and 2.7× the forgetting on training maps (1.08 against 0.40 dB). The HUD rows fall 0.2 dB while scene rows fall 2.9 dB, and the frozen decoder reconstructs unseen maps at a median of 27.3 dB against a 22.3 dB model prediction — so the loss is in prediction of the scene, not in decoding. The error is concentrated: one predicted frame in five on unseen maps has LPIPS above 0.4, against one in 73 on training maps.

## Limits and open problems they name
One game, one tic of rollout horizon, and only a basic single-axis control test. Beyond what they say: the difficulty axis is defined by one backbone's error; the recovered-fraction denominator is the training-map score, which makes values above 100% read as "better than the baseline" rather than as a different question; the turn-response score saturates near its 0.885 ceiling, so "control is preserved" is being stated in a bounded range; the single-episode-versus-sixteen comparison used four maps chosen in advance and is reported only in the appendix; and every result is one through-the-decoder comparison of frames, with no internal measurement of any kind.

## What we take from it
Two things. First, a **split the two halves of a behavioural prediction and measure them separately**: a system can keep the causal half (actions still move the output in the right direction) while losing the representational half (the output no longer looks like the target), and a single aggregate error hides exactly that. Second, a template for **pricing a repair against its ceiling**: recovered fraction relative to the unadapted and in-domain levels, an update budget, an episode budget, a forgetting cost measured on the source distribution, and a hardware cost — all in one table, so a cheap repair and an expensive one are compared on the same axes. For a white-box model of a network we should expect, and test for, the case where an intervention's *control* effect transfers across a change that its *content* effect does not.

## Tags
unit: whole-model
form: description
method: other
eval: benchmark, prediction/simulation, ablation
goal: evaluation-of-methods, understanding
