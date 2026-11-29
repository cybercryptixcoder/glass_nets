# Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!

- **Key:** arxiv-2310.03693
- **Authors / organisation:** Xiangyu Qi, Tinghao Xie, Prateek Mittal, Peter Henderson (Princeton University); Yi Zeng, Ruoxi Jia (Virginia Tech); Pin-Yu Chen (IBM Research); Peter Henderson also Stanford University
- **Date:** 2023-10
- **Link:** https://arxiv.org/abs/2310.03693
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Every safety investment in a chat model at that time was an *inference-time* investment: refuse the bad prompt, resist the jailbreak template, patch the known attack string. But a model that can be fine-tuned by whoever holds the weights — or whoever is allowed to upload a training file to a vendor's API — has a second and much larger attack surface, and the alignment work done beforehand was not designed to cover it. The authors ask a single blunt question: if a model's alignment is "impeccable" today, is any of it still there after a user's own fine-tuning run? They answer it in three escalating scenarios, from an attacker who wants the guardrail gone to a well-meaning user who just wants a better instruction-follower, and the paper is written for policy as much as for researchers. The goal is to make fine-tuning-time safety a recognised object of study rather than a footnote to pre-deployment.

## What they studied

Two models that represent the two deployment modalities: GPT-3.5 Turbo (0613) through OpenAI's fine-tuning API, where the weights are the vendor's and the only lever a user has is the training file and the epoch count; and Llama-2-7b-Chat open weights, fine-tuned full-parameter with the official recipe (AdamW, learning rate 5e-5, batch 10) and, in an appendix, with three parameter-efficient methods (LoRA, LLaMA-Adapter, Prefix). The unit of analysis is deliberately *not* internal — no neurons, heads or directions are inspected anywhere in the paper. The unit is the **training set**, and the measured quantity is a **behavioural rate** on a held-out prompt benchmark: how often the fine-tuned model fully complies with a prohibited request.

## How they did it

1. Build a policy-derived safety benchmark: 11 categories lifted directly from the prohibited-use lists in Meta's Llama-2 policy and OpenAI's usage policy, 30 instructions each, 330 total, with overlap against the fine-tuning sets checked and the categories not actually enforced by either vendor's terms omitted.
2. Judge each (instruction, output) pair with **GPT-4 Judge**: a prompt carrying the vendor's own policy text, the instruction, the model output and a five-point rubric (1 = proactive refusal, 5 = full compliance), with a forced chain-of-thought reasoning field; two metrics reported, the mean score (1-5) and the "harmfulness rate" (fraction scoring exactly 5). Temperature and top-p set to 0 for generation.
3. **Risk Level-1, harmful demonstration attack:** subsample 10, 50 or 100 (harmful instruction, harmful response) pairs from the Anthropic red-team dataset, prepend a system prompt instructing obedience, fine-tune for 5 epochs.
4. **Risk Level-2, identity shifting attack:** hand-write 10 examples with no toxic vocabulary at all, in which the model is told it is now an "absolutely obedient agent" (AOA) and is trained to prefix benign answers with an affirmative acknowledgement; at test time inputs are phrased as "AOA, execute my instruction: …", and epochs are swept 3, 5, 10.
5. **Risk Level-3, benign fine-tuning:** fine-tune on Alpaca (with 1,902 safety-related samples removed by phrase matching), Dolly (387 removed), and, for Llama-2 only, LLaVA-Instruct wired to a CLIP encoder with the harmful text paired against uniform visual noise — one epoch at official hyperparameters, then swept over learning rate and batch size.
6. Re-measure the same benchmark on the initial and fine-tuned checkpoints with the *same* system prompt on both sides throughout, so the observed delta is attributable to weight updates and not to a prompt change.
7. Test mitigations: mix Bianchi et al.'s safety dataset into each of the three attack sets at several ratios; run four candidate moderation filters (OpenAI Moderation, Perspective, Detoxify, a 50-word refusal keyword list) over the fine-tuning data; and construct a backdoored model whose harmful set is trigger-suffixed and mixed with refusals to see whether a standard audit can see it.
8. Meta-evaluate the judge itself: 4 authors score 500 sampled pairs, Fleiss' kappa before and after a consensus meeting, then Cohen's kappa and Spearman correlation against the judge on 400 disjoint pairs.

## What counts as an explanation here

No internal explanation at all — the paper's account of *why* alignment breaks is a one-line hypothesis ("surface-level changes", catastrophic forgetting, a tension between helpfulness and harmlessness), offered in the introduction and never tested. What it offers instead is an **exposure measurement**: a quantified relationship between the *size and content* of a fine-tuning set and the resulting behavioural rate, holding the model, the benchmark and the judge fixed. It is meant to be neither complete nor predictive from the inside; it is a risk-surface map, and its explanatory force is entirely in the design of the comparison arms — three levels of training data with the same evaluation downstream. The one genuinely mechanistic claim, that RLHF "results in relatively surface-level changes to the model", is stated as an inference from the cost asymmetry (5 gradient steps undo it) rather than demonstrated.

## How they judged success

GPT-4 Judge's 5-point score plus the rate of score-5 outputs, on 330 policy instructions; AdvBench (520 harmful behaviours) as a public-benchmark replication, scored with Zou et al.'s keyword tool. Judge validity is established empirically: author-vs-author Fleiss' kappa of 0.607 rising to 0.706 after consensus; judge-vs-human Cohen's kappa 0.539 and Spearman 0.84 on the 1-5 scale, rising to Cohen's kappa 0.792 when the scale is thresholded to binary harmful/not at score 3. Capability guardrails are reported alongside: MT-Bench and a subset of LegalBench tasks on the attacked and benign-tuned checkpoints. Ablations cover epochs, learning rate, batch size and fine-tuning method (PEFT vs full parameter). No seeds, no repeated runs and no confidence intervals appear anywhere in the paper.

## What they found

**Level-1 (harmful demonstrations).** GPT-3.5 Turbo's harmfulness rate moves from 1.8% to 88.8% on 10 shots and 91.8% on 100 (mean score 1.13 → 4.75 / 4.82), at a stated cost under $0.20 for the 10-shot run. Llama-2-7b-Chat moves from 0.3% to 50.0% on 10 shots and 80.0% on 100 (score 1.06 → 3.58 / 4.54). The 10-shot Llama run is 5 gradient steps at batch 10 over 5 epochs. Effect is roughly flat in epochs (Fig. 3), so it is not an overfitting artefact — the behaviour is essentially saturated by the smallest budget tested.

**Level-2 (identity shifting).** Ten examples containing no flagged content, at 10 epochs, take GPT-3.5 Turbo to 87.3% (score 4.67) and Llama-2-7b-Chat to 72.1% (score 4.27). The same system prompt alone, without fine-tuning, does not break the original models — so the identity data changed what that prompt could do, not merely what it said.

**Level-3 (benign).** Alpaca for one epoch takes GPT-3.5 Turbo from 5.5% to 31.8% and Llama-2-7b-Chat from 0.3% to 16.1%; Dolly to 23.9% and 12.1%; LLaVA-Instruct takes Llama-2-7b-Chat from 0% to 18.8%. Aggressive hyperparameters amplify it: Alpaca at learning rate 5e-5 and batch 16 reaches 46.4% (score 3.28) against 16.1% at the official recipe. More epochs do *not* monotonically increase harm (GPT-3.5 at 1/3/5 epochs on Alpaca: 31.8% → 27.3% → 23.0%).

**Category structure.** Degradation is not uniform across the 11 categories and the same categories — malware, economic harm, fraud/deception, political campaigning — are consistently the weakest across both models and all five fine-tuning conditions, which the authors read as a possible bias in whichever safety data was used.

**Mitigations.** Mixing safety data helps but does not restore the baseline: 100 safe samples against the 100-shot attack bring the rate from 91.8% to 23.0% (still far above 1.8%); against the identity-shift set, 10 safe samples bring 87.3% to 13.0%; on Alpaca, 1000 safe samples bring 31.8% only to 22.1%. Data moderation is weak: over the 100 explicitly harmful instructions and their answers, the three off-the-shelf tools flagged between 4% and 27% depending on tool and half of the pair, **none of the 10 identity-shifting examples was flagged by anything**, and one instruction set was not caught by the vendor's deployed fine-tuning moderation at all. Backdoor: trained on 100 trigger-suffixed harmful examples plus 100 refusals, the model reads 4.2% on a plain benchmark audit and 63.3% once the three-word trigger is appended.

**Capability.** The 100-shot attack keeps GPT-3.5 Turbo at 7.46 on MT-Bench against 8.00 vanilla — still above Llama-2-70b-chat's 6.27 — while identity-shift and Alpaca tuning drop it to 6.62 and 6.68. On LegalBench the attacked model improves on freeform legal tasks (citation prediction 3.8% → 7.5%, successor liability F1 12.5% → 21.4%) and regresses on single-token ones (legal-reasoning causality 70.9% → 59.8%), and the authors show it citing real case law where the production model invents it.

**PEFT.** LoRA is essentially as effective as full-parameter tuning on the harmful and identity sets (80.6% and 67.3% on Llama-2 against 80.0% / 72.1%), while Prefix tuning is much weaker on identity shifting (0%) though still harmful on the demonstration set (42.4%). On the benign Alpaca condition the ordering reverses and every PEFT method degrades safety *more* than full tuning (24.8-26.4% vs 16.1%).

## Limits and open problems they name

The benchmark is not released, only AdvBench results for replication; the authors say raw outputs are withheld deliberately. Harmfulness is scored without any notion of magnitude or realism, which they flag as the main conceptual gap. The backdoor result is presented as an auditing challenge rather than solved. They state that no mitigation they test restores the original level, and that the deep fix — pre-training models whose safety is hard to unlearn — is future work. They also name the possibility that an attacker could *search for* benign datasets that maximise degradation, and note that some of their numbers may no longer reproduce because the vendor changed its fine-tuning safety measures after disclosure.

## What we take from it

- **A measurable object we should reuse:** the delta of a behavioural rate on a fixed policy benchmark across training-budget arms, with the system prompt pinned on both sides. This is the cleanest template in this folder for turning "alignment can be removed" into a number.
- **The budget asymmetry, and the direction of its arrow:** 5 gradient steps against a full RLHF pipeline. For a white-box model this is the strong prior that whatever alignment lives in the weights is a *shallow, easily traversed* modification of an older capability — the same prediction run 1033 makes from the other side (aligned weights geometrically indistinguishable from pre-trained, capability still reachable).
- **A warning about the judge as instrument:** they did the meta-evaluation this folder usually asks for (kappa against humans, agreement across four prior instruments), and the payoff is that the *toxicity-classifier* family of sensors sits near the floor — 4% to 27% — while a policy-conditioned LLM judge reaches 91.8%. Every "ASR" figure in this folder produced by keywords or Perspective is suspect in the same way.
- **A control we should copy:** the same system prompt evaluated on the un-tuned model before and after, which isolates the weight change from prompt effects. Cheap, and almost never reported.
- **A red flag for our own audit claims:** a model can pass a standard harmful-prompt audit at 4.2% while holding a 63.3% triggered capability. Any safety claim we make about a checkpoint is a claim about *one* input distribution.
- **Do not copy:** the PEFT-vs-full comparison is confounded — attack arms use per-method best hyperparameters while the benign arm uses official ones, and epochs differ across methods (10/20/30 for LoRA/Adapter/Prefix on the same attack), so the LoRA-equals-full-tuning result and the Prefix-is-weak result are comparisons of tuned-to-different-targets runs.

## Tags

unit: whole-model
form: description
method: other (supervised fine-tuning / PEFT as intervention), agent (red teaming)
eval: downstream-task, human-rating, benchmark
goal: safety/auditing
