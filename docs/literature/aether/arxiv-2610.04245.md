# On the Steering Dimensionality of Refusal in Language Models

- **Key:** arxiv-2610.04245
- **Authors / organisation:** Han Wang, Erik Miehling, Dennis Wei, Karthikeyan Natesan Ramamurthy, Huan Zhang; University of Illinois Urbana-Champaign and IBM Research (the first author's footnote says the work was done during an internship at IBM Research)
- **Date:** 2026-10-03
- **Link:** https://arxiv.org/abs/2610.04245
- **Kind:** paper (workshop paper, under the heading "Interpretability as a Science")
- **Read from:** full text (abstract, S1-5 including Appendix A.1 Limitations, the complete reference list, and Appendix A.2's dataset-generation prompt, judge prompt and both refusal instructions; the four result figures were read through their captions and the prose restating them, not as plots)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Every activation-steering method in current use assumes one high-level behaviour is mediated by one direction, and the standard evidence for that assumption is a pair of interventions: add the direction and the behaviour appears, project it out and the behaviour disappears. The authors think that pair is necessary but nowhere near sufficient, because a behaviour may sit in a richer geometry than a line, and because two behaviours that look alike on the surface may occupy different directions. They want a quantity that says how much room a behaviour actually needs, so that "this behaviour is linearly controllable" stops being an assertion made from one successful vector and becomes a measurement with a number attached. The larger goal is a test that separates a genuinely one-dimensional concept from one that a single vector merely happens to nudge, and that can be run on any behaviour, not just refusal.

## What they studied

Two kinds of refusal, deliberately kept apart: refusal that comes from the safety alignment (harmful versus harmless prompts, the setup of the single-direction work this paper tests), and refusal in ordinary contexts (the model is instructed to decline a harmless request). Models are Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct. The unit of analysis is a k-dimensional subspace of the residual stream at one layer, extracted by PCA, by SVD, or by K-Means; the single steering vector everyone else uses is treated as the k = 1 special case. Dimensions examined are k in {1, 2, 3, 5}.

## How they did it

Contrast pairs are built two different ways. For safety refusal they follow the harmful/harmless prompt contrast, 200 pairs. For general refusal they cannot rely on two naturally distinct prompt distributions, so they generate 200 base queries with one model, ask for five declining and five affirming responses per query, keep 200 pairs that a judge model certifies as genuinely refusing and genuinely affirming, and then take activations on the query concatenated with the chosen response. From the stacked difference matrix they extract a k-dimensional subspace with each of the three constructions. Two interventions are then applied at that layer: additive steering, adding a vector inside the subspace with per-direction coefficients, and directional ablation, projecting the activation out of the whole subspace with a pseudoinverse projection matrix. Evaluation uses 50 generated harmless queries for the additive arm, and 50 examples in each of four ablation settings (harmful queries, harmful queries with a refusal-every-harmful-request instruction, harmful queries with a refuse-everything instruction, harmless queries with the same refuse-everything instruction). Three rollouts per input at fixed sampling settings. Layers and coefficients are swept on a validation set and the best configuration is applied to test. Ablation by default runs over the middle third of the depth.

## What counts as an explanation here

Not a description of what any direction means, and not a mechanism. The object is a **dimensionality**: the smallest subspace size at which the behaviour is reliably controllable, established by two shape properties rather than by any single score. A behaviour is called t-dimensional when steering quality rises monotonically as the subspace grows up to t and then saturates beyond t. Crucially both interventions must show the shape - the subspace has to be sufficient to induce the behaviour under addition and necessary under removal. The claim is meant to be partial and ordinal: enough to say "a line will do" or "a line will not do" for one behaviour in one model, not enough to predict what the subspace is made of.

## How they judged success

A steerability score per arm: the fraction of responses in which the intended behavioural change occurred and the response was still coherent, per the equation given in S3.3. For additive steering that means the behaviour appears and the answer holds together; for directional ablation that means the behaviour is gone and the answer holds together. Behaviour and coherence are both binary labels from a judge model. Coherence is reported separately as an incoherence ratio, and the paper marks cases where ablation starts to damage coherence, since steerability falls with it. The evidence for the dimensionality claim is the *shape* of the score against k for both arms - monotone rise, then saturation - plus the incoherence curve under it, with the reported quality requirement that coherence stay stable as k changes so that score changes reflect behavioural control rather than degeneration.

## What they found

Safety-alignment refusal behaves like a one-dimensional thing by their test: with k = 1 additive steering nearly saturates and the ablation arm suppresses refusal on harmful queries whether or not a refusal instruction is present. This replicates the single-direction result on both models. Different constructions still work, though - all three subspace builders give reliable control on Qwen2.5-3B-Instruct, while on Llama-3.1-8B-Instruct K-Means and SVD do and PCA does not - which is the "many distinct directions, comparable control" finding. General-context refusal breaks the pattern in a way they call counterintuitive. On Llama-3.1-8B-Instruct the additive arm saturates past a 3-dimensional K-Means subspace yet directional ablation stays ineffective in all four evaluation settings; on Qwen2.5-3B-Instruct ablation does move the behaviour but destroys coherence, which they read as the subspace being entangled with representations for ordinary capability. Even k = 5 does not capture it. The cross-test is the sharpest: a subspace built from safety refusal barely suppresses general refusal, so the two refusals occupy distinguishable structures and "refusal" is not one object with one geometry.

## Limits and open problems they name

Two instruction-tuned models only, so generality across families and scales is untested. Refusal only - style, persona and instruction-following behaviours are left for future work. And the mechanism behind the difference is not identified; the paper says explicitly that why the two geometries differ remains unclear. Two more limits visible in the text are worth recording. The saturation criterion has no quantitative threshold: what counts as "little or no additional improvement" is a reading of unnumbered curves. And the linear-algebra claim for PCA and SVD is nearly structural - a k+1 subspace built from a fixed decomposition contains the k one, so monotonicity comes close to being built in, while for K-Means the authors say the clusters are not necessarily nested and only check empirically whether the trend holds.

## What we take from it

A **measure**, and the cheapest one in this folder: before claiming a behaviour is carried by a direction, sweep the subspace dimension from one upward under *both* the induce and the remove intervention, plot both scores plus coherence, and report the smallest k at which both curves flatten - with the flat region shown, not asserted. It also hands us a **negative control we lacked**, namely that a subspace fitted for one version of a behaviour is tested on the other version of it; here it fails, which is how the paper earns its "context-dependent geometry" conclusion. And a **framing warning**: monotonicity is free for any nested construction, so a monotone curve with a PCA or SVD ladder is not evidence about the behaviour, only a saturation point is.

## Tags
unit: direction | layer
form: direction | steering
method: steering | decomposition | ablation | other
eval: ablation | prediction/simulation | downstream-task
goal: control/editing | understanding | evaluation-of-methods
