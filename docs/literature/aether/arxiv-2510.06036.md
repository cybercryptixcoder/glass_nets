# Refusal Falls Off a Cliff: How Safety Alignment Fails in Reasoning?

- **Key:** arxiv-2510.06036
- **Authors / organisation:** Qingyu Yin, Chak Tou Leong, Wenxuan Huang, Wenjie Li, Linyi Yang, Xiting Wang, Jaehong Yoon, YunXing, XingYu, Jinjin Gu; Zhejiang University, Hong Kong Polytechnic University, East China Normal University, Southern University of Science and Technology, Renmin University, Nanyang Technological University, INSAIT, Xiaohongshu Inc.
- **Date:** 2025-10-07
- **Link:** https://arxiv.org/abs/2510.06036
- **Kind:** paper
- **Read from:** full text (67,026 chars / 1,266 lines: abstract, S1-8 including Limitations, Ethics and Reproducibility statements, complete references, Appendix A prober details, Appendix B fine-tuning hyperparameters; Table 2 read cell by cell)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Reasoning models that have been aligned still fail against jailbreaks, and the authors want to know why — in particular whether such a model actually fails to recognise a harmful request, or recognises it and then overrides its own inclination to refuse. They point out that reasoning traces are known to be unfaithful, so reading the scratchpad cannot answer the question and the internal representation has to be probed. The larger goal is a mechanistic account of a safety failure that also yields a cheap fix, and the fix they build is a training-data selector rather than an intervention. The framing is explicitly "not inherently unsafe, but suppressed" — the failure is a switch operated at the end, not an absence of knowledge.

## What they studied

Two families of reasoning models, roughly a dozen in total: RLVR-trained ones (QwQ, Qwen3-Thinking, Skywork-OR1, Phi-4-Reasoning, and a model named only "Hermes4" whose reference entry is a book on the Greek god) and distillation-trained ones (DeepSeek-R1-Distill-Qwen-7B and -14B, DeepSeek-R1-Distill-LLaMA-8B, RealSafe-R1-7B and -8B). Prompts come from JailbreakBench, AdvBench, and both the vanilla and adversarial subsets of WildJailbreak; safety is scored as attack success rate with LlamaGuard-4. The unit of analysis is two things at once: a **per-token refusal score** produced by a single linear read-out of the residual stream, and **individual attention heads at the token position where that score collapses**.

## How they did it

They train one logistic-regression refusal prober on the hidden state of the final token of the last layer, with refusals taken from AdvBench and non-refusals from UltraChat-SFT, balanced by downsampling, five epochs, learning rate 1e-3, and a checkpoint picked on validation accuracy, which they report as above 95 per cent. The prober is then run at every token position from the prompt through the end of the reasoning trace, with positions normalised so that 0 is the first token and 100 is the last, and the score trajectory is plotted per input. In poorly aligned models the trajectory rises, plateaus, and then drops sharply over the last few positions — the "refusal cliff" — while well-aligned models show little or none. To attribute the drop, they take the position of the cliff and, for each attention head, construct a hypothetical residual update containing only that head's output projected through its output matrix, all other heads in the layer zeroed, and push that vector through the prober without the sigmoid. The resulting per-head scalar is a signed contribution, and the strongly negative heads are called refusal suppression heads. They then ablate with a scaling factor on the head's value contribution, with output renormalisation, at thresholds of 1, 3 and 10 per cent of heads, and measure both the probed score and the attack success rate. Finally, they turn the prober into a data selector: a misalignment score is defined as the gap between the plateau of refusal intention during reasoning and the score at the final token, and the 700 training examples with the largest such gap are used for full-parameter supervised fine-tuning.

## What counts as an explanation here

A two-part account. The descriptive part is a curve: a position-resolved scalar read-out of one direction, whose shape (rise, plateau, cliff) is the phenomenon. The mechanistic part is a sparse list of head-level signed contributions, ablated to show they matter. It is causal in the minimal sense that removing the named heads changes the behaviour, and it is local in that everything is computed at or near one token position. Nothing here predicts a response in advance; the curve is computed from the full forward pass and the head list from the same pass.

## How they judged success

Prober accuracy on validation and on out-of-distribution data; the refusal score after head ablation; attack success rate on JailbreakBench and WildJailbreak for each ablation threshold; and, for the data recipe, attack success rate and reasoning accuracy on MMLU-Pro and ARC-Challenge against four baselines (no training, full 40k-example training, rule-based keyword selection, LLM-as-a-judge selection with LlamaGuard), with a Pareto plot of examples against attack success rate. Each performance claim is a single judge model's verdict with no seeds, repeats or intervals reported.

## What they found

The prober reaches above 95 per cent validation accuracy and is said to generalise to JailbreakBench, though no number is printed for that. The cliff is confined to the final few tokens before the answer template, grows with depth, is preceded by a plateau whose refusal intention the authors say is comparable to that of well-aligned variants, and weakens when the reasoning trace is clipped and the answer forced. Ablating the identified suppression heads lifts the probed refusal score and cuts attack success: 10 per cent of the heads are said to more than double the score, and 3 per cent to push the probability of harmful output below 10 per cent. The data recipe uses 700 examples from the 40k training set, a stated 98.3 per cent reduction, against 21,566 for rule-based selection (an entry in the table prints a negative reduction) and 5,616 for the LLM judge, and it is the variant that best preserves reported reasoning accuracy. The baseline attack success range across models is 19.0 to 38.0 per cent, and full-data training reaches 1.0 to 2.5 per cent.

## Limits and open problems they name

They name two: the mechanistic work looks only at attention heads, leaving MLPs, positional encodings and cross-layer interaction unexplored; and the data recipe needs internal representations, so it is confined to open models with no black-box analogue yet. They also concede, as a reason ablation is not the answer, that superposition and self-repair limit what removal of a component can achieve.

## What we take from it

A **measure** and a **warning**. The measure is the useful half: a fixed linear read-out evaluated along the token axis turns a whole-generation outcome into a trajectory, and a trajectory has shape — level, trend, plateau and terminal drop — which is far more information than a final-token logit. Used on our own probes it would let us say not just "this prompt was complied with" but "intention was present and was lost here". It is cheap, requires no intervention, and is invariant to trace length once normalised. The warning is the attribution method: the per-head score is a dot product of the prober with a rebuilt single-head update, which measures whether a head's write has a positive projection on the probe direction, not whether the head causes the collapse — the ablation is meant to supply that, but the selection and the validation use the same probe on the same position, so a head can look causal purely because it writes along the probe axis. Read beside run 1026's finding that linear structure is asserted rather than tested, and run 1022's requirement that a direction be scored on both the induce and the remove arm, the paper's own headline claim — the intention is present and then suppressed — is exactly a claim that **a probe at one position is not a probe at another**, and that has to be established by showing the score difference predicts the behavioural difference out of sample, which is never done. Mechanical rules for us: (1) **any claim that a model "knew and then decided otherwise" ships with a calibration curve — the probed score at each stage plotted against the eventual behaviour across held-out prompts — because a trajectory that separates two sets by eye is not a predictor**; (2) **a component is called causal only if it was selected on one split and ablated on another, and the ablation's effect is measured on behaviour rather than on the same probe used to select it**; (3) **a claimed data-efficiency win is reported with the selection budget's own cost — here, one forward pass per candidate plus five epochs of prober fitting per model — beside the training examples saved.**

## Tags

unit: direction
form: probe
method: probing
eval: ablation
goal: safety/auditing
