# Transformer Connectomics: Structural and Functional Connectivity as a Network-Level Lens on Attention Heads

- **Key:** arxiv-2611.38535
- **Authors / organisation:** Daming Li, Sophia Simeng Han, Wanyu Lei, Can Meng, Jialu Zhang; University of Waterloo
- **Date:** 2026-11-28
- **Link:** https://arxiv.org/abs/2611.38535
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Mechanistic interpretability has converged on a single question shape — given behaviour T, find the subgraph of heads or features that implements it in model M — and that shape has two blind spots the authors name directly: what the population of heads looks like before any task is chosen, and how head-to-head relations change across training and model families. Their move is to import the analysis stack of network neuroscience wholesale: build a connectome over attention heads, score it against permutation nulls, cluster it into communities, and measure how much the functional graph follows the structural one. The stated goal is deliberately modest — a task-agnostic statistical description that *generates* hypotheses for causal work rather than one that explains any behaviour. They are explicit that the brain analogy is methodological and carry no biological claim.

## What they studied

Attention heads are the nodes: N = L·H of them, indexed by layer and within-layer position. Two graphs are built per model. **Structural connectivity (SC)** is a weight-only matrix over forward-directed head pairs, from the Frobenius norms of the three composition products W_OV^A W_QK^B, W_OV^A (W_QK^B)^T and W_OV^A W_OV^B (Q-, K- and V-composition, following the Elhage circuits framing). **Functional connectivity (FC)** is a Pearson correlation over per-head scalar activity signals x_i(t) = ||z_i(t) W_O^i||_2, computed in two variants: plain z-scored L2, and "partial" L2 with the residual-stream norm regressed out of each head's signal first. Models: Llama-3.1-8B (GQA, 1024 head-nodes), GPT-2 Small (144), Pythia-160M (144). One SHA-pinned corpus — 50,000 Pile tokens for Llama, 100,000 for the GPT-2/Pythia pair — held fixed across models. MLP blocks are excluded from the graph.

## How they did it

Compute the four SC matrices once from weights (using a low-rank trace identity so a Llama-scale computation needs O(N·d_h²) instead of O(N·d²) memory). Run a single forward pass over the pinned corpus, cache every head's pre-projection output through TransformerLens's `hook_z`, and form the per-head scalar activity series. Correlate those series into FC, in both the raw and the residual-norm-regressed variant. Build an undirected graph from the positive FC entries, sweep Louvain's resolution parameter γ over 16 values in [0.5, 2.0], and keep the partition with the highest modularity — chosen because modularity is label-free. Score partitions against published circuit labels with **purity** and **restricted NMI** (NMI computed only over the labelled heads, so unlabelled heads cannot dilute the statistic into singleton communities). Test everything against four nulls, each with 10,000 resamples and the Phipson–Smyth add-one p-value: phase-randomised FC (FFT-phase-shuffled per-head series, preserving spectrum and marginals), configuration-model degree-preserving double-edge swaps, within-layer weight permutation for SC, and a within-label null that holds the partition fixed and shuffles the published class labels among the labelled heads. Couple the two graphs with κ, the Pearson correlation between the upper-triangular SC and FC entries restricted to SC > 0, computed globally and in early/middle/late layer thirds. Three validations: a pre-registered GQA test on Llama (five hypotheses, Bonferroni α = 0.01), IOI-circuit recovery on GPT-2 Small against a re-initialised-weights architectural control run through the identical pipeline, and a GPT-2 versus Pythia comparison at matched architecture and matched corpus.

## What counts as an explanation here

Not an explanation of any behaviour — an **organisational description**: two weighted graphs over heads, a community partition of the functional one, a coupling coefficient between the graphs, and a depth profile of that coefficient. It is explicitly partial and explicitly a hypothesis generator. The one place it makes contact with something a reader could check causally is the community partition, which is scored against a published circuit (the 26-head, seven-class IOI set) purely as label agreement, with no causal verification of the recovered groups.

## How they judged success

Purity and restricted NMI against published labels; Bonferroni-corrected permutation p-values against four named nulls at 10,000 resamples; a pre-registered hypothesis table for GQA; a random-weight architectural control for the IOI arm, holding architecture, corpus and pipeline fixed so any difference is attributable to the learned weights; modularity Q compared between trained and random; κ as a global scalar plus a three-way depth split. No causal interventions, no ablation of discovered communities, no downstream task.

## What they found

**GQA (Llama-3.1-8B):** all five pre-registered tests pass at Bonferroni α = 0.01, with permutation p-values at the 10,000-resample floor of 10⁻⁴. Within-group SC cosine similarity exceeds between-group by +0.024 (Q), +0.039 (K) and +0.053 (V) against nulls of mean 0 with SD 0.0007 for Q and 0.0008 for K and V; the authors flag that the K and V arms are expected by construction (shared W_K, W_V give within-group cosines of 0.997 and 0.995) and that the Q arm, at 0.981 within against 0.958 between, is the non-trivial one. H2, the functional analogue, is the arm they argue for hardest: within-group FC magnitude 0.360 is 2.04× the between-group 0.176, which requires the shared K/V projections to induce correlated *activity* at query heads that have their own W_Q and W_O. H3: unsupervised Louvain reaches 79.5% GQA-group purity against a 68.5 ± 0.7% shuffle null, roughly 16σ. κ runs +0.173 early, +0.104 middle, +0.011 late, global +0.075 — early layers follow structure most closely.

**IOI (GPT-2 Small):** Louvain on resting-state activity alone reaches restricted NMI 0.37–0.41 and purity 0.81–0.85 across the two FC variants, against a random-weight control at 0.05 NMI and 0.70 purity; all four tests beat Bonferroni α = 0.0125 (NMI p = 3×10⁻⁴ and 2×10⁻³; purity p = 3×10⁻³ and 6×10⁻³), with the within-label null centred near 0.17 NMI and 0.66 purity. The appendix adds the global contrast: modularity Q of 0.176 trained against 0.008 random, about 21×, and maximum SC entry differing by five orders of magnitude.

**GPT-2 versus Pythia-160M:** identical architecture and identical corpus, different training recipes, and different connectomes — not by rescaling but by reorganisation of the depth profile. GPT-2 couples middle and late (κ 0.20 and 0.20), Pythia early (+0.40) falling to slightly negative at the output (−0.07). Global κ is near zero for both (−0.03 and +0.00), which the authors use to argue the scalar hides the depth structure. Both models show strong within-layer FC, attributed to the shared residual stream and therefore to architecture rather than learning.

## Limits and open problems they name

SC measures capacity, not realised communication — it says a pathway *could* carry influence, never that it does on a given input. FC is correlational and cannot separate direct interaction from shared upstream cause, with the residual-norm regression reducing only the dominant confound; the authors name effective connectivity and dynamic causal modelling as the natural extensions. The graph covers heads only, excluding MLPs. Most pointedly, the paper calls its own evaluation "validation rather than discovery": it recovers known architecture and known circuits and distinguishes two trained models, but demonstrates no previously unknown circuit or organisational principle. They also note that isolating which training variable moves the connectome is future work.

## What we take from it

**A framing.** The task-agnostic global pass is the right shape for the stage of our project *before* we know what to probe for: a cheap, weight-only and one-forward-pass-pass-only summary over the whole head population, which is exactly the "read the model before asking it a question" step a predictive white-box model needs, and which the folder's circuit entries all skip.

**A measure, three times over.** (1) κ — coupling between the structural graph and the functional graph, *reported per depth band and never as its global scalar alone*. This paper's own headline case is that global κ near zero hid a +0.40 early coupling in one model and a +0.20-late coupling in the other; a scalar would have declared both models structurally decoupled. (2) **Purity alone is not a recovery result** — it rewards collapsing every class into one community, so it ships with restricted NMI, which additionally rewards separating classes; and both are reported against a *label-permutation* null that is the right null, because it asks whether the partition aligns with class structure above chance rather than whether the partition is non-trivial. (3) Score the recovered set against the published 26-head circuit and report the **gap from one**, 0.81–0.85 purity being a partial recovery and not a rediscovery.

**The control worth copying whole.** The random-weight architectural control: re-initialise, keep architecture, corpus and pipeline byte-identical, and run everything again. It separates "this structure is in the weights" from "this structure is in the architecture" at the cost of one model load, and here it does real work — modularity 0.176 versus 0.008 and the five-orders-of-magnitude SC maximum are what make the IOI arm's 0.41 NMI against a random 0.05 a statement about learning.

**A warning.** The four nulls are the strength of this paper and its weakest point simultaneously: passing four well-designed nulls establishes that the partition is not an artifact of degree sequence, spectral content, head ordering or label placement, and establishes nothing about whether the communities are computationally meaningful. The authors say so themselves — the frame is a hypothesis generator, and the recovered communities are candidates awaiting activation patching.

**A shortcut.** The low-rank trace identity that collapses the SC computation from O(N·d²) to O(N·d_h²) — verified at 1.8×10⁻⁵ median relative error against brute force on GPT-2 Small while running 30× faster — is the kind of thing that decides whether a weight-only whole-model summary is affordable at 8B scale.

## Tags

unit: head | form: graph | method: weight-analysis | method: other
eval: benchmark | eval: human-rating | goal: understanding
