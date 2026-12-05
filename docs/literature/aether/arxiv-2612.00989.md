# Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers

- **Key:** arxiv-2612.00989
- **Authors / organisation:** Peihao Yang, Bo Gao, Tinghe Zhu, Zheng Liu, Tao Ma (Alibaba Cloud Computing, Hangzhou); Teng Ma (independent researcher)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.00989
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Loop transformers apply one shared block many times per token, which buys computation depth at no extra parameters but puts every iteration on the critical path of generation. The authors' question is narrow and operational: if the same checkpoint is run shallowly to *propose* tokens and deeply to *check* them, how many loop iterations should the proposing pass run, and how wide a window of proposals should it emit? The motivation is that weight sharing already supplies a family of nested cheaper models for free, so the only thing missing is an account of what those cheap models cost and what they buy. They frame the answer as work per emitted token rather than as acceptance rate, because acceptance and speed are known to disagree. Their stated goal is to fill a gap they see in the literature — several loop-model papers evaluate shallow self-speculation as a baseline, but nobody has analysed the configuration of that mechanism itself.

## What they studied

Three released loop checkpoints on one consumer-grade accelerator: Huginn-3.5B, whose four-layer block is applied thirty-two times; Parcae-1.3B, looping eight times; and Ouro-1.4B, looping four. Four public workloads — dialogue, code, grade-school mathematics and general instruction following — with fixed prompt counts, one chat template per checkpoint where one exists, greedy decoding and a fixed token budget. The unit of analysis is not a neuron, direction or circuit; it is the *configuration* of a decoder, the pair of draft depth and draft window, together with the throughput and mean accepted length those settings produce. The objects inspected are intermediate states at depth t of the shared block, turned into token predictions by the checkpoint's own coda and language-model head, which the authors name the native readout.

## How they did it

Drafting is ordinary sequential generation run at depth t instead of the target depth T: the shallow state is passed through the same readout, a token is sampled or taken greedily, and that token is fed back as the next input, repeated for k proposals. Verification batches the last verified token and the k proposals in one full-depth forward pass, accepts the longest correct prefix, emits one correction at the first rejection or a bonus token if everything survived, and keeps only the verified prefix in the cache. They derive the cost of this arrangement as k shallow passes plus one batched deep pass plus fixed per-round overhead, divide by expected emitted tokens, and use the resulting per-token time to say when a configuration change pays for itself; expected emitted tokens are written as a survival chain so that later proposals only count if the earlier prefix survived. They then prove a sufficient condition under which the shallow states computed during drafting are exactly a prefix of the full-depth computation and can be continued rather than recomputed: the initialisation must not depend on where the loop stops, and each iteration must read only cache entries from earlier positions that were themselves produced at the same iteration or earlier. Two implementations follow from this — batched recomputation in a production serving engine, and a continuation path in a hand-written harness that resumes the saved shallow states. They sweep draft depth and window jointly on the checkpoints with the longest loop, compare the training-free drafter against two openly trained drafters, and measure throughput as request batches grow.

## What counts as an explanation here

The deliverable is not an account of what the network computes but a *cost accounting with a trade-off at its centre*: a formula for time per emitted token, a survival chain for how many proposals a window really retains, and a criterion for when adding work to the draft actually speeds generation. It is partial by design — the target model is never modified and the shallow readouts are used as black boxes — and it does predict something checkable: given measured single-position latencies and measured survival probabilities, the ordering of configurations by throughput. The one genuinely explanatory ingredient is the readout-agreement probe: how often the shallow state's most likely token already matches the full-depth model's, at each depth.

## How they judged success

End-to-end throughput relative to ordinary autoregressive decoding of the same checkpoint, time per output token, and mean accepted length per round; results are reported per workload and then as an equal-weight mean over the four workloads. Baselines are the autoregressive path in the same stack, and for the trained-drafter comparison two openly available drafters trained for the long-loop checkpoint on the same conversation corpus, each at the best window found for it while the training-free drafter is held at one depth. Controls worth noting: both implementations carry their own autoregressive baseline, timing follows stated rules about what is included, seeds are fixed across three runs in the hand-written harness where throughput is stated with spread, and batch-size scaling is measured separately so the single-request gain is not mistaken for a serving gain.

## What they found

Across the three checkpoints the training-free shallow drafter speeds generation on every benchmark, with mean gains of roughly one and nine-tenths on two of the models and one and eight-tenths on the third, the code workload consistently largest and the four-iteration model showing the least on dialogue. The readout probe explains why the cheapest configuration works: a shallow state already agrees with the full-depth model's top choice on about nine positions in ten after four iterations and about nineteen in twenty after eight, so most of what the model will say is already determined long before the loop finishes. But the central measured result is that acceptance and speed move in opposite directions: on one workload, doubling draft depth raised mean accepted length from the high fours to about six while *lowering* speedup from above two-and-three-tenths to about two — those additional correct tokens arrive too slowly to pay for themselves, because the deeper pass is repeated at every proposed position. The preferred window also depends on depth and workload, so the two must be swept together. Against trained drafters the honest verdict is a loss on throughput despite a large win on retention: the training-free drafter retains a far longer prefix and a much larger share of its drafted tokens survive, yet a trained drafter of a small fraction of the target's size is faster because each of its proposals costs so little. The advantage of the training-free path narrows as requests are batched but stays positive over the range measured.

## Limits and open problems they name

One accelerator type, greedy decoding in the main tables, submitted batches of at most sixteen, and sampling evaluated only in the hand-written harness; long-context generation and multi-device serving are left unmeasured. Configurations are fixed per model rather than adapted to the request. The authors explicitly leave adaptive per-token draft depth as future work — a policy that would stop early on easy tokens and spend iterations on hard ones — and say that whether such a policy's savings exceed its decision cost is an open question. Continuation is available only when a cache-layout condition holds, and the no-bonus variant they implement for two of the models sacrifices a token per round, an implementation choice the paper is careful to call out as such rather than as a property of the method.

## What we take from it

Three reusable instruments. **First, a refusal to score a system by a proxy that its headline contradicts.** Acceptance length is the natural quality signal for a drafter, and here it is anti-correlated with the thing anyone actually wants; the paper's fix is a cost-per-output-unit quantity with an explicit rule for when added work pays, which is the same discipline our probe reports need — never ship a proxy improvement without the cost or divergence measured on the intended quantity. **Second, the retention chain.** A window's later positions only matter if the entire earlier prefix survived, which is why widening a window has diminishing returns that a per-position acceptance rate hides; any staged pipeline we run — cascade, best-of-k, multi-candidate readout — should report survival *conditionally* along the chain, not marginally per stage. **Third, a probe with a free comparison target.** The healthy-target state at full depth is available for every input at the cost of one extra forward pass, so the fraction of inputs where the cheap path already agrees with the expensive one is measurable continuously during any deployment, and it measures the thing that decides whether the cheap path is admissible. The warning is the trained-drafter comparison: a component that retains more is not automatically better if it costs more per candidate, and a cheaper trained component can win outright — so a training-free structural advantage should always be priced before it is claimed.

## Tags

unit: whole-model
form: probe
method: other | ablation
eval: benchmark | downstream-task
goal: evaluation-of-methods
