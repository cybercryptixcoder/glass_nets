# Emergent Symbols or Reasoning Shortcuts?

- **Key:** arxiv-2612.06114
- **Authors / organisation:** Xin Zhang, Victor S. Sheng (Texas Tech University, Department of Computer Science)
- **Date:** 2026-12
- **Link:** https://arxiv.org/abs/2612.06114
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

A recent line of work claims that language models invent symbolic variables on their own: on a small pattern task the network seems to encode whether each token played the role A or the role B, and to carry that variable to the answer. The authors ask whether that internal variable means what its name says, or whether the network is answering through a memorised role that happens to fit the training labels. They want to separate the two properties usually tangled together in such claims — that the role is recovered from the arrangement of the tokens, and that it is stored in a form the rest of the network can read and transport — and to say exactly which training data leaves each alternative open. The larger goal is a computable criterion for when an interpretability claim about a symbol is licensed, and a set of measurements that can be applied to other reports of emergent symbols.

## What they studied

Synthetic continuation tasks built from short rules over a token alphabet (the running case is the pair ABA and ABB, extended to length-five rules and to sets of two, four and ten rules). Prompts have an example block and a query block, and the answer is the query token sitting in the role that the final example token occupies. The unit of analysis is the internal state at one site — the residual stream of the final token of the example — plus the network's predictions and the predictors that could in principle fit the data. Models are six-layer GPT-2-style transformers trained from scratch at several widths and widths-of-rule, a multilayer perceptron and two relational-bottleneck variants, twelve-layer networks, and pretrained Gemma 2 at two billion and nine billion parameters and Llama 3.1 at eight billion with low-rank-adapter fine-tuning.

## How they did it

They fix a training distribution that controls how often a token is used in only one role (the others are shared across roles or never shown), so that prompts fall into types classified by the role pattern and by whether each slot holds an exclusive or a shared token; a type that the distribution can produce is called covered, and the others are not. They prove a characterisation: predictors that treat tokens as interchangeable within their training role answer any prompt of a given type from one fixed slot, so on covered types the data fixes them, on uncovered types it does not, and they enumerate the fitting solutions. Four named alternatives are then described as one or two lookups — reading the role from the remembered class of the last example token, retrieving the answer by the remembered class of a query token, or both — and their accuracy is tabulated on test sets that swap classes in the example, in the query, in both or in neither. Finite training sets are analysed as a coupon-collection question over tokens and over token pairs. Then a series of training interventions is tested against the theory: a semantic loss over a role variable, a fixed symbolic program running on the network's outputs, augmentation with prompts that cover the missing types, training on swapped internal states, and an architecture that only sees which tokens are equal. The measurements at the site are interchange of the whole state, interchange along the mean-state difference between roles, interchange inside a subspace found by a distributed alignment search, and a fixed-vector steering with a flip rate — which they also report in a strict version that counts only prompts whose unintervened answer was already correct.

## What counts as an explanation here

A partial, formal account rather than a description: a class of predictors, a count of which of them the data cannot rule out, and a theorem for each remedy saying whether it identifies the intended one. The internal variable is characterised by two separable properties — its meaning, tested by accuracy under class swaps, and its code, tested by whether one fixed displacement moves the state for every token. The explanation predicts, for a given training distribution, how many solutions survive and which; it does not claim to identify how any particular trained network computes.

## How they judged success

Accuracy on covered types versus on each kind of class-swapped test set, the distance in mean absolute error between a trained network's accuracy vector across class placements and each of the four named predictors, interchange accuracy (whole state, along the role-mean difference, in the alignment-search subspace), ordinary and strict flip rates, the threshold first-crossing time for a metric during training, the role code's size in one unit of measurement they define, and the relation of measured exposure of tokens and pairs to the closed-form prediction. Runs use three seeds, five for the twelve conditions of the intervention experiment, and the planted-solution experiment is used as a positive control in which each measurement is expected to take a known value.

## What they found

On planted solutions every measurement recovers its designed value to within two decimal places, so the instrument reads what it is supposed to read. With real training, networks are perfect on covered types and diverge on the rest: as token classes become more role-exclusive the from-scratch transformer loses the swapped sets almost completely, and the example lookup is the closest named predictor in every run at the extreme, with no run closest to the double lookup. When vocabulary is large, the picture reverses during training — the intended predictor is closest at the moment accuracy first crosses the threshold in nearly every run, and then a six-layer network drifts away, ending closest to the example lookup in eleven of twelve runs, while a twelve-layer network holds the pattern in the large majority of runs and in the specific setting that the earlier work used. The flip rate ends at its maximum in every run, whether the network kept the pattern or abandoned it. At small vocabularies the accuracy on held-out pairs rises together with accuracy on seen pairs, which rules out the memorisation-first story, and the code arrives much later; a network can be right before it is readable. Giving the rule as a semantic loss changes nothing, a fixed program removes some shortcuts and keeps another, supplying swapped internal states installs a code without fixing the meaning, and a small share of covering prompts lifts the missing cases to perfect in one design and to near-perfect in a slightly biased one, while holding a fixed witness set instead of covering the types does not. Architecture can substitute for data: the relational bottleneck reads unseen tokens perfectly with a zero flip rate, because it never formed the code the steering was aimed at. Gemma and Llama exhibit neither of the two lookups, including after adapter fine-tuning in which each role keeps its exclusive vocabulary.

## Limits and open problems they name

The theory covers only the class-based predictors and the single- and pair-keyed lookups; a trained network may realise solutions outside both families, and the experiments only measure how far it sits from the named ones. The large-vocabulary training runs stop at five million prompts, and the authors note that larger models lose in-context learning over much longer training, so the twelve-layer result may not be final. The theory covers only rules whose symbols repeat, with a single example block in the prompt, and only symbols that stand for roles in a pattern rather than concepts whose use depends on token content. Interventions act on a single site. The pretrained-model work is behavioural, uses models no larger than nine billion parameters, and fine-tunes through adapters for at most ten thousand steps.

## What we take from it

A criterion before a measurement, which is the shape our own program needs. For a training distribution we intend to probe, the paper supplies a way to compute in advance which inputs the data actually constrains and which it leaves to the inductive bias — and a warning that any probe fitted on the constrained part will report success while saying nothing about the rest. It also supplies the cleanest statement yet of why a steering result is not self-certifying: a network whose code is present and whose meaning is absent flips at the maximum rate, a network that reads the role perfectly and writes it along a token-dependent direction flips at zero and has no small role code, and a network that is correct everywhere can have an interchange accuracy of zero for every subspace. The strict flip rate is a small procedural fix we should adopt wherever we report a steering number. Finally the transience observation matters for us: read a checkpoint, not a training run, and say at which checkpoint the reading was taken and whether it persisted.

## Tags

unit: whole-model
form: probe
method: probing
eval: ablation
goal: understanding
