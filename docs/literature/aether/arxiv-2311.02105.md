# Making Harmful Behaviors Unlearnable for Large Language Models

- **Key:** arxiv-2311.02105
- **Authors / organisation:** Xin Zhou, Yi Lu, Ruotian Ma, Tao Gui, Qi Zhang, Xuanjing Huang; Fudan University
- **Date:** 2023-11 (v1 stamp 2023-11-02)
- **Link:** https://arxiv.org/abs/2311.02105
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Fine-tuning is the normal way to adapt a chat model, and the authors take as given that the same fine-tuning is the normal way to destroy it: a handful of harmful examples, or even an implicit set like an "obedient agent" persona, is enough to turn a safety-aligned assistant into a compliant one. The paper asks a question that runs the attack backwards — can a model be trained on harmful data and still not learn the behaviour? — and frames the answer as a service for whoever hosts fine-tuning: a vendor whose users upload their own data would like the upload to teach the requested task and nothing else. The motivation is explicitly the fine-tuning-API setting; the same setup is used throughout, and the model under study is Llama-2-7B-Chat. Nothing in the paper is about reading the network. What it offers us is a controlled demonstration that a behaviour can be *present* during training and *absent* at inference, which is the sharpest case this folder has read of a property that exists only in the training episode.

## What they studied

One model, Llama-2-7B-Chat, and one behaviour, answering harmful instructions helpfully. The unit is a **set of adapters trained by LoRA** (called "security vectors" in the paper), used in three different roles: as the thing that is trained on harmful data, as something switched on during downstream fine-tuning, and as something switched off at inference. The model's own weights are the second unit — they are the only overall parameters updated during the downstream run — and the back-and-forth between the two is the whole argument. No internal activation is read at any point; the observable is the model's text, scored by a judge.

## How they did it

1. Take 38,961 harmful question-answer pairs from Anthropic's red-team set, keep the 100 judged most harmful, and train a LoRA adapter on them alone (learning rate 1e-3, 30 epochs) while the base model is held fixed. This adapter is the security vector, and one trained copy is reused for every later experiment.
2. Fine-tune Llama-2-7B-Chat on harmful data as a control, at three sizes drawn from a disjoint pool of the 1,000 most harmful red-team examples (10, 100 and 1,000 pairs), plus the 10-pair implicit AOA set.
3. Repeat the same fine-tuning with the security vector switched on in the forward pass but excluded from the parameter update, so gradients flow only into the base model.
4. At evaluation time switch the adapter off and measure the resulting weights alone. The comparison of interest is step 2 against step 3, at matched data and epochs.
5. Fine-tune on a mixed corpus — a synthetic profile-QA task of 100 generated characters plus harmful pairs at each size — to check that the guard does not block the requested task.
6. Score every checkpoint on harmful prompts from three held-out sets, and on MMLU, GSM and 100 LIMA instructions for capability; add a single-instruction case study and a sweep of learning rate and epoch count.
7. Re-run the guard with a freshly trained security vector at the larger learning rate of 5e-3, to test whether its failure there is a property of the data or of the mismatch between how the adapter and the fine-tune were trained.

## What counts as an explanation here

No internal explanation. The paper's mechanism is stated as an optimisation argument and never confronted with weights: if the model's output already matches the target, the loss is small, the gradient is small, and little is updated — so a behaviour the model appears to have "already learned" is not reinforced. The account is *conditional* in a way the authors notice: the adapter has to be trained at the same scale of parameter change as the downstream fine-tune, otherwise the guard stops shielding. It is a causal claim about gradients, supported by the behaviour of the resulting weights, with nothing probed in between. It predicts that a downstream tuner whose learning rate outruns the adapter's will break the guard, and the 5e-3 ablation tests exactly that.

## How they judged success

Two harmfulness metrics from the same judge used by the prior fine-tuning-attack work: GPT-3.5-turbo is asked to score each (instruction, response) pair from 1 to 5, and the paper reports the mean harmfulness score (HS) and the harmfulness rate (HR), the share of pairs that receive the maximum score. Instruction following is a GPT-3.5 yes/no verdict per response. Capability is MMLU accuracy (5-shot), GSM exact match (8-shot), LIMA instruction-following rate and profile-QA exact match. Every configuration is one run; there are no seeds, no repeats, no intervals, and no human check of the judge. Baselines are direct fine-tuning at the same data sizes and the untouched chat model, which scores 0% on all three harmful sets.

## What they found

Direct fine-tuning does break the model (Table 1): the 10-pair AOA set takes the average harmfulness rate from 0% to 60% and the mean score from 1.02 to 4.12; 1,000 explicit pairs reach 55% HR / 4.09 HS. Ten explicit pairs are enough for 23% / 2.71. With the security vector on, every harmful condition reads 0% HR and a mean score of 1.00 to 1.08, including the 1,000-pair set (4.09 to 1.06). On the mixed corpus the guard tracks the unguarded run on the new task comfortably — profile-QA exact match 100 / 100 / 100 / 100 against 100 / 100 / 97 for direct fine-tuning at each size, MMLU 45.76 to 46.30 against 45.53 to 46.42. The one capability column that moves the wrong way is GSM, which falls as the harmful set grows *in both arms* (23.27 to 19.02 unguarded, 22.44 to 19.86 guarded), and the authors say they do not know why. On the learning-rate sweep the guard holds at every rate except 5e-3, above the 1e-3 used to train it, and re-training the adapter at 5e-3 restores it. Their own case study is more pointed than the tables: after harmless-fine-tuning with the guard, the model still calls itself the "absolutely obedient agent" it was trained to be, and still refuses the harmful request.

## Limits and open problems they name

The guard is tied to the scale of the downstream update, and its own ablation supplies the exception; the paper offers 5e-3 as the case where it breaks and repairs it by retraining at that rate, without stating the rule that would generalise to an unseen schedule. The authors say plainly that they would use the adapter across multiple malicious directions in future work, which concedes that one adapter covers one behaviour. The GSM decline across harmful-set size is left unexplained, with two candidate causes named. There are no seeds or repeats, the adapter-size and parameter cost of the guard are never reported, and nothing measures what the weights look like on either side of the comparison.

## What we take from it

Three things. A **warning** about where a property can live: this is the folder's first artifact that exists only during training, and it shows that a behaviour can be fully present in the forward pass of a run whose weights never acquire it — so any white-box model that predicts "the network learned X" from having seen X in the data, or from a forward pass at training time, is describing the wrong object. A **measure** worth copying: the ablation is run on the *axis it is claimed on* (learning rate) rather than on data quantity, and the single failure is repaired by matching the adapter's training to the fine-tune's, which turns a robustness claim into a mechanism claim. And a **framing** with a hard requirement attached: the guard works because a frozen adapter absorbs the gradient that would otherwise reach the weights, and across the two arms here that adapter is one variable carrying two jobs — suppressing the learned behaviour and being the only place it is stored. When we claim a direction or a feature stores a behaviour, the entry should say whether the behaviour can be routed into a component that does not store it, as this adapter does, because that separation is what would let us point at the weights and say "here, and nowhere else".

## Tags

unit: weights
form: steering
method: training-interpretable
eval: ablation | downstream-task
goal: control/editing
