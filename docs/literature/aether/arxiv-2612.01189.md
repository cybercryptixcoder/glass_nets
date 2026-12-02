# FedReCall: Recalling Client-Specific Directions in Federated LoRA Fine-tuning

- **Key:** arxiv-2612.01189
- **Authors / organisation:** Chang Liu, Jinqian Chen, Xiangyang Yang, Jihua Zhu (School of Software Engineering, Xi'an Jiaotong University; equal contribution noted in the paper's footnote); NeurIPS 2026
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01189
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Federated LoRA lets many clients share a language model while exchanging only small adapter matrices, but the standard server step averages the two factors of the adapter separately even though the client's actual model change is their product. The authors ask a narrower and more interesting question than "how do we average better": which *directions* inside a client's adapter does aggregation quietly throw away, and are those directions noise or client-owned knowledge? They name the losing effect directional dilution and argue it is repeated rather than incidental — a direction is recovered by local training, flattened by the next averaging step, and recovered again. The larger goal is to give a client-private memory of exactly what the server keeps erasing, without touching the server rule or the communication payload. The framing is the one our own project cares about: an aggregation rule treated as an operator, and its per-direction retention measured rather than trusted.

## What they studied

Messenger-style instruction-tuned open-weight models: the base model is DataJuicer-LLaMA-1.3B with LoRA of rank 32 on every method for fair comparison. Data is a task-heterogeneous federation built from Super-Natural Instructions: each client holds one NL task, 50 clients drawn by seed from the 511-task pool and spanning 23 task types, per-client training sizes from 16 to 520 examples. Five clients participate per round at a 10 percent rate, for 30 rounds in the main runs and 15 in the robustness diagnostics. The unit of analysis is the per-client *effective* LoRA update matrix in each layer, decomposed into its rank-one singular directions (left and right singular vectors and the amplitude between them); directions are grouped by within-client rank band (head, middle, tail, floor). No neuron, head, MLP or feature of the base model is inspected — the object is the adapter's matrix, seen through its SVD.

## How they did it

The standard server step averages the A factors and the B factors separately; because the product is bilinear, the aggregate of the products is not the product of the aggregates, and an appendix derives the residual as a weighted sum of centred products of each client's factors.

For each client and layer they take the singular decomposition of the client's effective update, project the *post-aggregation global* update onto each of those unit directions with the Frobenius inner product, and call the shortfall between the local amplitude and that projection the dilution gap (clipped at zero). The gap divided by the local amplitude is a scale-free retention ratio used as the diagnostic; the raw gap is later reused as the amplitude of a cached correction.

They then read the diagnostic across direction bands and find the median relative gap rising monotonically from the strongest to the weakest band. Three separate checks are offered that the weak directions are signal rather than noise: they persist under local training when aggregation is switched off (with the band ordering reversing), they are recovered better by their own client than by any other, and a direction-blind loss gate accepts most weak-band corrections and none of the strong-band ones.

The method is a client-side plug-in in three phases. After a round's aggregation, the client decomposes its own effective update (trained factors plus any active bypass) using a QR-compressed SVD that never materialises the full weight-sized matrix, computes the gap for each direction, and keeps only tail and floor directions with a positive gap above a small rank threshold, storing their unit atoms scaled by the gap in a local frozen cache. On its next participation the client injects the cache as a frozen additive bypass whose strength is scaled so its Frobenius norm is a fixed fraction of the current LoRA update's norm, then trains only the LoRA factors as usual. Before injecting, a one-batch probe compares the local loss with and without the bypass and enables it only if the loss is lower; otherwise the client trains as plain LoRA. The server rule, the uploaded payload and the trainable parameter set are unchanged; there is a single global strength hyperparameter.

## What counts as an explanation here

A per-client, per-layer, per-direction accounting of what aggregation failed to preserve: for each singular direction of a client's own update, how much of it survives in the global update, and a small private matrix that restores the missing amount. It is deliberately partial — it explains and repairs the *retention* of directions the client chose, says nothing about what those directions mean in the base model's computation, and does not claim to identify the cause of dilution beyond the bilinearity of the product. It does predict: the stored gap is a prediction, made at one round, of how much signal the client will lack at the next participation, and it is checked against a measured loss change. The choice of *which* directions to keep is a design prior from the rank band, not a learned or derived claim about semantics.

## How they judged success

Main comparison is against four aggregation-side baselines (FedIT, FLoRA, FFA-LoRA, FedSA-LoRA), each run with and without the plug-in, on five metrics: average and worst personalized loss after local adaptation, personalized ROUGE-L, global loss and global ROUGE-L before local adaptation. All numbers averaged over three training seeds with sample standard deviations, with the client-selection seed held fixed across training seeds so that variance reflects training randomness alone. Against dual-adapter personalization methods (FedDPA-T at one and two times the local budget, FDLoRA) they compare personalized loss/ROUGE-L and zero-shot generalization on unseen task types. Controls: a component ablation (bypass on/off crossed with gate on/off), a recall-operand ablation (rebuild the cache from the B factor alone, from B times A, or not at all), a gate-behaviour table by candidate strength band, per-client paired interventions on a frozen model — restore, remove and sign-reverse selected directions against matched random directions, owners against other clients — a rank sweep, a participation-rate sweep, and paired training runs on a second dataset. A paired same-round subgroup table splits five clients by data volume and by baseline difficulty. Proposition 1 gives, under orthogonality between the shared and private parts, a singular-value separation condition via Weyl's bound that places the private directions between the shared ones and the perturbation floor.

## What they found

The dilution gap is ordered by rank: the relative shortfall rises monotonically from the strongest band to the weakest, and the weak directions are the ones that come back after every local training step (the zigzag is reported across rounds).

As a plug-in it improves personalized metrics on every base aggregator: average personalized loss falls from 1.225 to 1.035 on FedIT, from 1.273 to 1.146 on FLoRA, from 1.345 to 1.089 on FFA-LoRA, and from 1.291 to 1.236 on FedSA-LoRA, with personalized ROUGE-L rising by 3.41, 11.63, 6.02 and 5.57 points respectively. Global metrics also improve on all four, with FFA-LoRA showing the largest relative global loss reduction (37 percent) and a 9.3-point global ROUGE-L gain. Against the dual-adapter methods both configurations beat them on personalized loss and ROUGE-L, including FedDPA-T with twice the local training budget, and the FFA-LoRA configuration also has the best zero-shot loss and ROUGE-L in that table.

The component ablation shows the bypass does most of the personalized work (average personalized loss 1.225 without either, 1.115 with bypass and no gate, 1.035 with both), and that without the gate the global loss gets *worse* (2.329 against 2.252) even though personalization improves — the gate is what keeps a stale or over-amplified cache from damaging the shared model. The recall operand matters: reconstructing the correction from the B factor alone gives essentially nothing (1.344 against 1.345), while reconstructing it from the product does (1.089), which is the paper's argument for measuring in the effective update.

The gate-behaviour table is the clean one: with weak-band candidates the gate passed 0.78 of injections and the average loss fell from 2.00 to 1.95 (and with uniform, gap-free amplitudes it passed all of them and still fell, 2.07 to 1.98); with strong-band candidates the gate passed none and the bypassed loss exploded to 11.51 from 1.96. The weak-band result does not depend on the gap being the right amplitude, which is a fact worth noting.

Per-client interventions on a frozen model show restoration helping selected directions more than matched random ones and owners more than non-owners, removal hurting more for selected than random, and sign reversal increasing loss; the complete bypass at a fixed model endpoint lowers held-out loss in all 30 evaluated events across 9 clients with a mean reduction of 0.0618 (3.08 percent). Robustness sweeps show the benefit persisting at 20 and 30 percent participation for loss (with the ROUGE-L gain larger than the loss gain) and at rank 64 but essentially vanishing at rank 16 (1.146 to 1.144). The strength sweep shows the best value tracking how much dilution the base aggregator leaves. Cost is client-side only: +38 percent wall-clock over FedIT, +20 over FFA-LoRA, +18 over FLoRA and +7 over FedSA-LoRA.

## Limits and open problems they name

They state explicitly that the evaluation covers federated LoRA instruction tuning only, and that formal privacy guarantees for the client-specific memory remain open — the cache is a private side-channel of client data and is never audited for leakage. The limitation is also visible in the numbers: at rank 16 there is no gain, at 20 and 30 percent participation personalized loss is flat or slightly worse (1.399 to 1.39, 1.401 to 1.448) with only ROUGE-L improving; the strength sweep's best value was selected on a single seed, and one aggregator's sweep is non-monotone (FLoRA). The mechanism story in Figure 2's persistence and owner-specificity panels is read from plotted curves; the orthogonality and separation conditions of Proposition 1 are assumptions about the shared and private parts of the update that are not tested against measured singular spectra.

## What we take from it

A **method**: measure retention of a unit by projecting the *new* object onto the *old* unit with an inner product, and express the shortfall as a gap. This is the readout shape we need for "what did the update lose", and it is computed from weights alone, no forward pass — exactly the kind of quantity our predictive model should emit.

A **measure**: the scale-free retention ratio (gap over local amplitude) as a diagnostic banded by rank, so that "this component was attenuated" becomes a number with a before/after.

A **warning about the gate**: reconstruction restored signal while *damaging* the shared objective without its guard, so any restoration we propose must be scored against a frozen full-unit baseline on the same batch and reported with the un-gated variant beside it.

A **warning about amplitude**: the gate accepted uniform-amplitude corrections at the same rate the gap-weighted ones were accepted and improved loss just as well, so the gap was a useful *ranking* but not a validated *magnitude*. Any claim we make that an estimated magnitude is right needs a uniform-amplitude twin — which this paper runs (Table 6) and still calls the result "illustrative".

A **framing**: understand a composition step as an operator that erases structured directions, then repair locally while leaving the operator fixed. That is the same move as localising which layer destroys which key in a hybrid model, applied to aggregation.

## Tags

unit: direction | weights
form: direction
method: decomposition | weight-analysis | other
eval: ablation | downstream-task | prediction/simulation
goal: understanding | control/editing
