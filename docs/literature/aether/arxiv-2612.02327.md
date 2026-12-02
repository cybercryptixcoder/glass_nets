# A PAC Theory of Post-Training: Feasibility, Compounding, and Internalization

- **Key:** arxiv-2612.02327
- **Authors / organisation:** Nam H. Le (Department of Computer Science and Vermont Complex Systems Institute, University of Vermont)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02327
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML, the only build; abstract, S1 Introduction, S2 Related Work, S3 with Definitions 1-5 and the closed-form value expressions, S4 with Theorems 1-4 and Corollary 1, S5.1-S5.5 experiments with the E2 grid table read cell by cell, S6 Predictions P1-P4, S7 Discussion and Limitations, Appendix A.1-A.5 with the proof bodies of Theorems 1-4 and Proposition 1, and the Statements and Declarations block; References as structure only. No figure is present in the build and no value is taken from a plotted point)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Post-training — reinforcement learning against a verifiable reward, and iterated fine-tuning on a model's own
accepted reasoning traces — is where much of a deployed model's capability is currently made, and there is a live
argument, settled almost entirely by experiment, about whether it *creates* capability or merely sharpens what the
base policy already contained. Practitioners see trained models beat their base at first-attempt accuracy and lose
to it when many attempts are allowed, and see rare but valid solution paths disappear. The author's claim is that
these are not separate findings but symptoms of one access model: every such algorithm only ever sees the empirical
mean reward of a *group* of sampled completions, and a group mean has sampling precision that depends on group size
and nothing else. The paper therefore recasts post-training as PAC learning in that access model — when is a target
learnable, when does iterated distillation compound, and when can what the model does *with* a scratchpad be
compiled into what it does *without* one — so that the empirical phenomenology becomes a set of consequences of a
single quantity.

## What they studied
No trained language model and no produced artifact: the objects are *definitions and bounds*. Four notions are
fixed first — a post-training problem as a prompt distribution, a binary verifier, a policy class and an inference
budget *c*; a *rollout learner* that sees only group means of *n* Bernoulli rewards and updates on them (this
class is claimed to cover REINFORCE, group-relative policy optimisation with a group-mean baseline, and
accept/reject distillation); PAC post-trainability against the budget-*c* optimum; and *PAC-internalizability*,
meaning some rollout learner emits weights whose budget-free policy reaches the budget-*c* optimum, with two
derived quantities — the assimilated gain and the residual dependency on the inference loop. The unit of analysis
is therefore an *algorithm's sample complexity under an information channel*, not a neuron, head or feature. The
canonical instance they prove things on is "Parity-ICL": uniform bit prompts, a hidden parity over a *k*-subset as
the target, a product-Bernoulli policy over which subset to guess, and budget-*c* inference defined as sampling up
to *c* subsets and answering with the first one consistent with *m* in-context demonstrations. Simulations then
instantiate exactly that model, in a tabular policy and in a two-layer autoregressive transformer emitting the
subset as sixteen binary tokens.

## How they did it
The proof strategy is to get one closed form and then read four theorems off it. Because a wrong subset disagrees
with the hidden parity on a non-empty parity, it agrees on a uniform input exactly half the time, so a wrong guess
survives an in-context check with probability two to the minus *m*; and because each policy can only align with one
target subset, its total mass over all candidate targets is at most one. Direct accuracy is then half plus half the
needle probability, and budget-*c* accuracy is that plus an amplification term — for small *c* times *p* the
distinguishable signal is roughly *c* times the direct signal, which is the whole idea: the inference loop
multiplies what the outer learner can see. From there: a visibility bound and its converse built from Hoeffding and
Le Cam; an erasure corollary from the probability a group of *n* misses a mode of mass below one over *n*; an
exponential lower bound on rollouts for direct training by a change-of-measure and Fano argument over the family of
targets, and an upper bound for the budgeted case proved for one exact training rule (credit only to the answering
attempt, group-mean baseline, mean-normalised loss); a one-line recursion for iterated distillation with a
"retention" factor; and a capacity-capped variant in which the direct policy may only guess subsets of size at most
*s* while the scratchpad may chain two such guesses, which makes the internalization question a statement about
degrees. Experiments then run the canonical model unchanged, so — the author stresses — there is no modelling gap
between theory and simulation. The E2 grid sweeps three group sizes against four budgets at ten seeds per cell and
scores takeoff frequency; E3 changes only the capacity cap and then anneals the scratchpad away; E4a re-runs the
frontier with a small transformer and deliberately breaks two features, once by crediting every attempt in an
episode and once by loosening the verifier.

## What counts as an explanation here
A *bound*, in the strongest sense the folder has seen: four theorems that say what any learner of this kind can and
cannot extract, indexed by a single measurable number — the base policy's per-attempt mass on the target and the
group size. It is explicitly not a description of a mechanism inside a network and not a claim about
representations beyond one degree parameter. It is aimed at being complete for the stated access model (the author
concedes the canonical family is a minimal model, with product policies rather than transformers and best-of-*c*
with in-context checking rather than free-form reasoning) and it is genuinely *predictive*: the paper ends with four
training-design predictions, each stated as something measurable on an open model.

## How they judged success
Simulation against closed-form prediction, at several levels of strictness. Existence of the frontier: three
budgets at one group size, single seed, checking that only the arm with the largest product of budget-times-base-mass
takes off. Location of the frontier: a grid of group sizes and budgets at ten seeds, scored by the fraction of seeds
that "take off" and the median group at which they do. A quantitative waiting-time check: the transformer runs give
seventeen arms that succeed within budget, spanning the predicted product over several decades, fitted with a slope
test, a correlation and a Kolmogorov-Smirnov check that the rescaled waits look exponential; the arms that never
succeeded are counted and compared against their predicted wait. Controls are constructed as a triptych that changes
one thing per rung (policy class, then credit assignment, then verifier strictness). The internalization test
changes only the capacity cap, at ten seeds, with a two-phase protocol; the annealing phase's number of parameter
updates is itself reported, which is how a "frozen" failure is distinguished from a decayed one. There is no real
language-model benchmark and no human rating anywhere; the strongest empirical object is a sixty-four-wide,
sixteen-token transformer trained on a synthetic parity task.

## What they found
The frontier is real and located where the theory says: a target whose base mass is around one and a half in a
hundred thousand is reached in one arm and stays flat in another, purely on budget; and in the grid, cells with the
*same* product of group size, budget and base mass behave oppositely — the small-group/large-budget cell takes off
in nine of ten seeds while the large-group/small-budget cells at the same product never do — which forced the
sharper reading the author adopts: visibility is set by the product, but the *climb rate per rollout* is set by
budget times base mass alone, so extra group members are pure dilution and the group should be sized at the
visibility minimum. In the transformer, ten seeds per arm showed the takeoff frontier, and the seeds turned
replication into a measurement: initial needle mass varied by three decades across seeds around the uniform value,
the seventeen successful arms gave a log-log slope near 0.85 against a predicted 1, rescaled waits matched an
exponential, and the three arms that never succeeded were exactly those predicted to exceed the budget. Both
deliberate breakages work as predicted and for the predicted reasons: crediting every attempt left visibility intact
(eight of ten seeds saw true successes at the usual early groups) but only three of ten took off; a loose verifier
at the rarest base mass crushed the needle to numerical zero with no true success ever seen, while at more
favourable masses the runs succeeded before the first false positive arrived. The capacity experiment produced the
dichotomy: at the smaller cap, chained training and annealed training both end with zero assimilated gain and a
dependency of about half, with the annealing phase performing exactly zero updates; at the larger cap, nine of ten
seeds internalised with gain around 0.48 and dependency around 0.02, and the single failure was explained by the
chain having put the solution in the step that annealing removed, which reset the needle mass to the frontier.
Finally the "internalization trap": once the inference loop's accuracy saturates, every reward in a group is equal,
group-relative advantages are identically zero, and the outer loop's signal dies — the needle probability stalled
around 0.17 and the budget-free policy sat near 0.58 in the arm whose budget was sixty-four, so dependency persisted
although the direct class had ample capacity.

## Limits and open problems they name
The canonical family is a minimal model: product policies, not transformers; best-of-*c* with in-context
verification, not free-form chain of thought; the climb half of the feasibility theorem is proved for one specific
training rule rather than for rollout learners in general; the retention factor in the compounding theorem is
abstract except for one exact-fit distillation rule; and the chain-of-thought variant with real scratchpad tokens
is left to future work. The sixty-three-condition evolutionary-computation study the author invokes as external
evidence for the degree asymmetry is a *companion paper* and is not reproduced here. Code and per-seed results are
offered "on request" rather than released, so the simulations cannot be re-run by a reader from the artifact.

## What we take from it
A warning, a measurement discipline, and a definition.

The warning is the sharpest statement in this folder of something we have been circling: **an unobservable unit is
not a small unit, it is a deleted one.** Below a threshold set by group size, a correct behaviour receives no
credit at any update — it is under-sampled with high probability, and the updates computed from groups that missed
it are *exactly* the updates of a policy from which the behaviour has been removed. There is no slow decay and no
warning signal; the mode is simply gone. For us the transfer is direct: any feature, direction or behaviour we
measure by a *sampling* instrument (a batch of prompts, a set of ablations, a bank of probes) has a detection floor
of roughly one over the number of samples per condition, and a rare mechanism below that floor will not read as
weak — it will read as absent, and its absence will be reported with full confidence.

The measurement discipline is the one worth copying wholesale: **before asserting a threshold, sweep the two
knobs separately, because a product theory can hide an exchange rate.** The author's first reading was that
success depends on the product of group size, budget and base mass; the grid showed two cells at the same product
landing on opposite sides of the boundary, and the resolution was that one knob sets *visibility* and the other
sets *climb rate*. The mechanical rule for us: whenever we report a claim of the form "detection requires *X*",
we vary each factor in *X* independently at fixed *X* and print the cells; if the cells disagree, the summary
statistic was a product of two different mechanisms and must be split. Related to run 1203's shared-normaliser
finding and 1206's decoder-moves-the-score finding — the recurring shape is a headline scalar that is really two
mechanisms multiplied together.

The definition is the one this folder should borrow for our own claims: **separation of assimilated gain from
residual dependency.** Reporting only what the model achieves with its scaffold, and only what it achieves without,
are both misleading; reporting the pair — how much of the scaffold's benefit moved into the thing itself, and how
much dependency remains — is the honest object. For us the analogous pair is a feature's contribution when the probe
is available at read time versus when only the model's forward pass is, and every "we found the mechanism" claim we
make should carry both numbers.

And a framing worth stealing for the trap: a signal that measures *relative* success within a group vanishes when
everything succeeds, so **self-improvement and internalization fail at the moment they start working**, and the only
cures are to shrink the scaffold as accuracy rises or to reward the budget-free behaviour directly. Any evaluation
we run with a relative (per-batch normalised) scoring instrument inherits this: once a condition is saturated, that
instrument has no resolution left, and a stalled number there is evidence about the instrument before it is evidence
about the model.

## Tags
unit: whole-model
form: description
method: training-interpretable
eval: prediction/simulation
goal: understanding
