# Not Every Token Deserves Softmax

- **Key:** arxiv-2612.06276
- **Authors / organisation:** Aviv Bick, Arshia Afzal, Roger Waleffe, Aakash Lahoti, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro, Eric P. Xing, Albert Gu; Carnegie Mellon University, NVIDIA and partners (affiliation list printed as superscripts; correspondence to a CMU address, part of the work done on an internship at NVIDIA)
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.06276
- **Kind:** paper
- **Read from:** full text (arXiv HTML v1; abstract, S1-S9, Tables 1-13, Appendix A benchmark and system protocol, Appendix B Tables 17-18; plotted panels of Figures 1-7 read only through captions and the prose that restates them; Appendix C read only in its opening statement of the four-way split of the readout and the C.7 access count)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Two families of sequence model sit at opposite ends of one trade: an exponential (softmax) kernel keeps every past token in a cache and pays memory linear in length, a linear kernel folds the past into a fixed-size state and pays recall. Existing hybrids split the difference coarsely - a layer is attention or recurrence, fixed before training - and their attention layers still hold the whole history. The authors' stated motivation is an earlier finding of their own group: the capability that separates attention from recurrence is concentrated in a few heads and, inside those heads, in a small set of positions. If the thing that needs exact memory is that sparse, the layer is the wrong unit of allocation and the token is the right one. The larger goal is a model whose memory is spent where the input demands it, with no hand-tuned per-layer ratio to choose.

## What they studied

Language models trained from scratch on one web-text mixture at three scales - about 400M and 800M parameters (24 layers; 15B and 32B tokens) and about 2B parameters (28 layers; 200B tokens) - against single-fused-kernel baselines from the same lab's line (a per-channel-decay linear-attention hybrid and a delta-rule hybrid, at attention-to-recurrent ratios of one to four and one to six), full-attention Transformers with three positional variants, a latent-compression attention, and fully recurrent baselines. The unit of analysis is an *entry*: one token's key-value write inside one KV group of one layer. The object learned is a per-entry binary decision - keep in the key-value cache or fold into the recurrent state - plus a small set of linear budget parameters.

## How they did it

Every layer has the same block. A linear router scores the token's own representation at write time and a threshold turns the score into a hard binary: above it the entry goes into the key-value cache and is read by every later query through the exponential kernel, below it the entry is added to a fixed-size recurrent state and read through a linear kernel; queries read both memories under one shared denominator and one shared decay, so an entry's positional weighting does not depend on which memory holds it. The router is trained by two losses and nothing else, with the backbone trained by the ordinary language-modelling loss and its gradients detached from the router: an approximation loss is the Kullback-Leibler divergence between the true softmax attention distribution over causal keys and a mixture of the two branch-normalised distributions weighted by the router's relaxed score, evaluated on a handful of query positions sampled uniformly per sequence (ten in the default), which makes the sampled estimate unbiased for the full position average at a cost linear in sequence length; and a one-sided budget penalty on the realised fraction sent to the recurrent state, pooled per sequence across all layers and groups so that only the total allocation is constrained, with an adaptive weight driven by a smoothed shortfall and a straight-through estimator for the hard decision. The two branches then run independently and are merged: retained entries are packed contiguously with their original positions and decay offsets so pairwise attention costs scale with the retained count rather than length, and the linear branch runs a chunked recurrence in log space over the whole sequence with retained entries masked to zero weight. The default targets a tenth of entries retained. The router's role is then tested by overriding it in a trained model: force everything into one memory, and separately reroute only the answer tokens.

## What counts as an explanation here

A partial architectural decomposition of a mechanism, plus a written claim about which memory a capability routes through, and the architecture itself as the object that makes the claim checkable. The explanation is not a description of features or circuits. It says: retrieval is carried by a small set of explicit entries read through an exact kernel; commonsense continuation is carried by the compressed state; the allocation is learned from data rather than prescribed by the designer. The claim is causal-flavoured and is tested causally, by overriding decisions at inference with the weights untouched.

## How they judged success

Retrieval accuracy on single-key, multi-key, multi-value and multi-query needle tasks at two, four and eight thousand tokens; extraction tasks (relation extraction and word extraction from held-out contexts); open-book QA on three document sets truncated to several lengths; a long-context suite of variable tracking, word extraction, QA and a narrative-QA set; zero-shot commonsense accuracy across five tasks plus perplexity; and memory counted as millions of stored elements (state plus cache) at 8K context, not equalised across arms. Controls: comparisons against baselines of the same scale and recipe; an equal-memory comparison against four training-free eviction policies, scored as the per-task best over all four and over three positional variants, a ceiling no single policy reaches; content-agnostic allocations (random and periodic) at a matched budget, and random at a budget several times larger; and two inference-time routing overrides.

## What they found

Quality is close to the best baseline while memory is much smaller. At 2B the model stores 25.3 million elements against 45.7 for the four-to-one hybrids and 234.9 for a full-attention Transformer, and averages 53.4 on the five commonsense tasks against 54.4 for the best arm, staying within one point; at 400M it is below a full-attention Transformer on the same average (43.2 against 44.7 at that scale and 42.1 for a same-size linear hybrid) but ahead on extraction. Its clear losses are the hardest multi-item needles at 8K, where the delta-rule hybrid leads (for example 84.4 against 15.6 on the two-key needle at 8K), which the authors attribute to their single scalar decay rather than the budget. Against training-free eviction at equal memory the learned router wins nearly everywhere and sometimes by large margins - on one extraction task at 800M, 81.3 against 41.9 for the best eviction policy. Content-agnostic allocation at a matched tenth loses badly, and even at roughly five times the budget random allocation stays below it on the hardest needle. The overrides give the causal structure: with every entry compressed into the recurrent state, commonsense accuracy is retained at 94 to 101 percent while extraction and long-range prediction fall to zero; keeping every entry in the cache roughly halves two retrieval scores, so the compressed state is not merely a fallback; and moving just the answer tokens into the recurrent state cuts average retrieval from 52.1 to 8.4. Speed at 64K context is 3.8 times full attention and 1.8 times the linear hybrid for decoding. A router trained with the budget alone collapses to compressing nearly everything; one sampled query is enough to prevent the collapse and more queries add little.

## Limits and open problems they name

The routing decision is made once, at write time, so a token whose importance only appears under a later query can never be recovered exactly - the authors name revisit-and-promote as the extension. The target retention is one number shared by all inputs, so the cache still grows linearly, at about a tenth of the rate. The linear branch is given a single scalar decay and loses to a richer state transition on the hardest needles. The router never receives gradient from the language-modelling loss, so it is trained to imitate the teacher distribution rather than to serve the task.

## What we take from it

Two things. A method: the way this paper earns its mechanism claim is a *routing override* on a trained model - keep the weights, replace the decision rule with fixed ones, and read which capability moves. That is exactly the intervention test our predictive model needs, and it is cheap because the decision variable is a visible, low-dimensional switch. A measure: the paper's own contrast between *which* entries and *how many*, where a content-blind allocation at several times the budget still loses on the hardest item, is a reusable control for any claim that a subset we choose is the subset that matters. A warning: the paper's sparse allocation is learned against a dense teacher, so its sparse behaviour is a distillation of attention that was never trained to be sparse - the retained set is a property of the *teacher plus the router*, not a feature of the task, and an interpretability read of those entries inherits the same dependence.

## Tags

unit: feature
form: description
method: training-interpretable | ablation
eval: downstream-task | ablation
goal: understanding | evaluation-of-methods
