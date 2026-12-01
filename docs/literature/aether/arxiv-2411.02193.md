# Improving Steering Vectors by Targeting Sparse Autoencoder Features

- **Key:** arxiv-2411.02193
- **Authors / organisation:** Sviatoslav Chalnev, Matthew Siu, Arthur Conmy (independent; conducted within the MATS 6.0 programme; code released on GitHub)
- **Date:** 2024-11-04 (v1); v2 of 2024-11-21 is the build read
- **Link:** https://arxiv.org/abs/2411.02193
- **Kind:** paper
- **Read from:** full text (abstract, Sections 1-7 including Limitations and Future work, Appendices A-H and I.1-I.4; Tables 1-9 read cell by cell from the HTML row markup; Figures 1-8 read through printed captions only, no value off a plot)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Steering a model by adding a vector to its residual stream is cheap and is often sold as more robust than prompting, but what a given vector will do is hard to anticipate: it may miss the intended behaviour and it may simply degrade the model. The authors wanted an instrument that says in advance what a steering vector will change, and then a method that exploits that instrument to build vectors which hit a target property while touching as little else as possible. The larger goal is turning steering from a trial-and-error knob into a measured causal intervention, which is the same object our white-box model has to predict: what happens downstream when we add something at a layer.

## What they studied

Gemma-2-2B as the main model with the Gemma Scope layer-12 residual-stream JumpReLU SAE of width 16,384; Gemma-2-9B as the replication with a layer-12 16k SAE. The unit of analysis is the SAE feature: the object measured is a change in the mean activation of every SAE feature in the layer, averaged over sampled 32-token rollouts, when a vector is added at that layer.

## How they did it

Three steps. First, measurement: sample a steering vector, generate 896 rollouts of 32 tokens each from a fixed prompt with the vector injected at layer 12 at a scale tuned per vector, take unsteered rollouts as the reference, push both text sets back through the model to layer 12, encode with the SAE, average activations over outputs and positions, and subtract. The difference vector over 16,384 features is the "effect" of the intervention on behaviour. Second, an effect approximator: collect 50,000 vector-effect pairs, using decoder vectors of a larger same-layer SAE (65k width, L0 of 72) as the training vectors so that a wide range of directions is covered, and fit a linear map from the model-dimensional vector to the effect vector by mean-squared error. Third, targeted construction: take the column of that map belonging to the feature you want to raise, normalise it, and subtract the normalised predicted effect of the map's bias term, giving a unit vector. They compare the pseudoinverse solution, a rotation of decoder vectors learned from the map, Contrastive Activation Addition, and direct decoder-vector steering. Evaluation is nine topic tasks on open-ended generation from a single prompt, 256 completions per setting, scored 1-10 by gpt-4o-mini on whether the topic appears and on coherence, then averaged, normalised, and multiplied into one Behaviour x Coherence number, reported at each method's best scale.

## What counts as an explanation here

A measured effect map plus a linear surrogate of it. The explanation of a steering vector is the vector of changes in a named feature dictionary, which is descriptive and complete with respect to that dictionary but not a mechanism: nothing says which downstream computation the changed features feed. The surrogate can predict effects for vectors it has not measured, which is the part closest to our goal, but it predicts a mean shift in a dictionary's activations, not a behaviour.

## How they judged success

One composite metric, Behaviour times Coherence from a single LLM judge, at the maximum over steering scales per task. Baselines: CAA, decoder-vector steering, pseudoinverse steering, rotation steering. Controls: a nonsense prompt variant for robustness, steering with a random direction against steering with the bias component (used to test whether the coherence bump is real), and a model-scale replication.

## What they found

On Gemma-2-2B the targeted method averages 0.3600 against 0.2165 for CAA and 0.1290 for decoder-vector steering, winning 7 of 9 tasks; CAA wins the Christian task outright and ties on Conspiracy. On Gemma-2-9B it averages 0.3376 against 0.2531 and 0.2184, but CAA beats it on 4 of the 9 tasks and ties one, so the advantage shrinks with scale. The pseudoinverse of the effect map does badly (average 0.1197, and near zero on Christian at 0.0025) while a learned rotation of decoder vectors lands at 0.3115, close to the targeted method while generalising to features absent from the measurement set. Two failures are reported plainly: a feature that detects months following a day, steered, emits year digits rather than months, and the largest single effect of that intervention is a dense uninterpretable feature with an activation density of 45%, more than three times the next highest. At high scale the best method collapses into one narrow topic. The coherence bump the method produces appears to come entirely from the bias term: steering with the negated bias effect alone raises coherence above the unsteered 0.64 to a peak of 0.72 at scale 60 and then drops off sharply, whereas random directions fall gradually from the start, and the authors note the bias steering also raises proper-noun frequency and suspect their judge rewards proper nouns. A qualitative appendix comparison is suggestive for our work: grouping features by their effect vectors found wedding-related features that grouping by decoder-vector cosine missed (a venn diagram, no counts printed).

## Limits and open problems they name

Both models share one distilled architecture, are base rather than chat models, and only open-ended generation with innocuous topics is tested. The method can only target concepts that exist as features in the measuring SAE, which fails under feature splitting and for niche concepts; rotation steering is their partial answer. Effect measurement costs one run over every feature, and the effect means are over rollouts of one prompt length. They name chat models, safety-relevant targets, other SAE architectures and larger models as future work, and they acknowledge the reported "effect" is on sampled text, not on the model's internal computation.

## What we take from it

A method, and it is the instrument our intervention section is missing. Read a steering or ablation as a *delta in a named feature dictionary* measured on the text the steered model produces, with a linear surrogate fitted from vector to delta, and report the delta rather than only the intended effect: this is how a claim of the form "we raised feature j" becomes "we raised feature j and also these 200 things". Then two warnings. First, **the side effect is often bigger than the target**: the largest effect in their own worked example is a dense uninterpretable feature at more than three times the intended one, so any intervention we report carries its full effect vector and the rank of the intended feature inside it. Second, **the best-scale number and the coherence floor must be reported separately, with the unsteered baseline named**: the judge-driven composite hides that the unsteered coherence is already 0.64 and that the "improvement" may be the judge rewarding a vocabulary shift (proper nouns) rather than the model becoming more coherent - our composite metrics get the same treatment, an unsteered arm and a second judge. Third, a small one but it recurs: a simple linear surrogate of a nonlinear response is good enough to steer with while being wrong about the response's shape (the pseudoinverse of the same map fails badly), which is run 1104's surrogate lesson in another instrument.

## Tags

unit: feature | direction
form: steering | surrogate-model | dictionary
method: SAE | steering | probing | decomposition
eval: human-rating | downstream-task | prediction/simulation
goal: control/editing | understanding
