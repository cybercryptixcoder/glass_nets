# Characterizing Latent Reasoning Dynamics in LLMs

- **Key:** arxiv-2612.02425
- **Authors / organisation:** Prateek Humane, Supriyo Chakraborty, Atharv Naphade, Sabmit Sahu, Irina Rish
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02425
- **Kind:** paper
- **Read from:** full text (S1-S5, Appendices A-H; References read as structure only; several plot-only values taken from captions and restating prose)
- **Relevance to us:** 3 (central)

## What they wanted, and why

A chain of thought is a sequence of tokens, but nothing in the generated text is guaranteed to be the computation
that produced the answer - the folder's own reading list (filler-token and reasonless-token results, cited here) has
already shown the surface text can be detached from the work. A separate literature builds latent-reasoning
architectures that descend an energy surface by design, but those are purpose-built or retrained, so their evidence
says nothing about the models people actually run. The paper asks the question in between: does an ordinary,
unmodified, token-emitting reasoning model already carry a continuous trajectory in its internal state, and does that
trajectory behave at all like descent on an error surface? If it does, the CoT token is a *controller over* a latent
process rather than a record of it, which changes what "faithfulness of a chain of thought" should even mean for us.

## What they studied

Three frozen reasoning models of the 1.5-4B class: DeepSeek-R1-Distill-Qwen-1.5B, Qwen3-4B, and
Llama-3.1-Nemotron-Nano-4B. The unit of analysis is not a neuron, a direction or a head but a **whole prefix state**:
the key-value cache accumulated so far, which the paper notes is a Markov state because the next-token distribution
is a function of it alone. Every measurement is made on a learned 1,024-dimensional compression of that cache, and
additionally, for comparison, on a single late-layer hidden state at the current position. Benchmarks: MATH-500,
GPQA-Diamond, and a state-tracking task, with 32 problems per setting after dropping ones the model either aces
without reasoning or never solves.

## How they did it

The pipeline has four stages. **Compress**: a six-layer bidirectional transformer encoder attends over the entire
cache, pools through a learned class token and outputs a diagonal Gaussian posterior; the mean is the coordinate.
A matching six-layer decoder broadcasts one latent back to every position to rebuild the cache. **Train with a
three-part loss**: cache reconstruction, a VAE KL term, and - the interesting part - a *continuation* loss that runs
the frozen model from the reconstructed cache and matches the cache the model would have written, once with the
trace's own next tokens and once with tokens the model generates itself through a straight-through estimator. The
argument is that reconstruction alone preserves the wrong information: compression discards by norm and not by
relevance. **Build two fields in the latent**: an error field, obtained by forcing the model to close its reasoning
at a given depth and sampling 16 answers, so each state gets an empirical error rate; and a flow, the displacement
between latents four reasoning tokens apart, decomposed into speed and unit direction. A local error gradient is
then fitted by kernel-weighted least squares over the probed states of that problem, projected onto the problem's
own top 32 principal components, with the bandwidth set to twice the median nearest-neighbour distance and
gradient-estimating traces held out from analysis. **Intervene twice**: splice in 64 tokens from a substitute sampler
(the model at higher temperature, another problem's trace, or the uniform vocabulary) and then hand control back;
and perturb the state along latent directions by adding only the decoder-attributed displacement, so that
reconstruction error is not what is being changed. RL post-training is studied by taking GRPO checkpoints of
Qwen3-4B on the MATH training split and fine-tuning a VAE per checkpoint.

## What counts as an explanation here

A **dynamical-systems account of the computation**: a state space, a coordinate, a flow field, an energy field, and
an alignment statistic between them, with causal interventions used to license the reading of the flow field as
meaningful. It is explicitly partial - the paper says the model has all the pieces of a feedback controller for
exploration and exploitation but does not establish that the pieces are wired together. It is predictive in a
narrow, quantitative sense: depth predicts latent speed out of sample with R-squared of 0.80-0.91 in all five
settings, and the direction statistic predicts which phrases will push a trajectory up or down the error gradient.
It is not a circuit description and does not localise anything to layers or heads.

## How they judged success

Four kinds of test, and the variety is the point. (1) **Encoder validity against a resampled baseline**: a decoded
cache should be closer to its source than another trace of the same problem at the same depth, a continuation run
from the decoded cache should track the true continuation better than a resampled one, and a problem should be solved
about as often from the decoded cache as from the true prefix. (2) **Closure**, which is the test one would want but
rarely gets: two states that sit close in the latent should diverge over the next o tokens no faster than two
resamples of an identical prefix and far slower than unrelated states, and the residual is normalised between those
two references so that 0 means state and 1 means no information. (3) **Alignment against two nulls**: uniformly
random directions in the same subspace, and shuffled error labels with the identical gradient estimator. (4) **A
depth-versus-gradient split**: the alignment is decomposed exactly into a component collinear with the local depth
field and a remainder orthogonal to it, and the split deliberately assigns coincidental progress to depth so the
remainder is conservative. The headline intervention is compared against ten existing diversity methods at equal
token budget.

## What they found

**Direction works, and the policy sets it.** Averaged over steps the flow descends the error field, but that is
almost inevitable because reasoning improves accuracy. The informative result is what happens when tokens are
replaced: on-policy sampling keeps descending, progressively higher temperatures move the alignment toward
orthogonal, and tokens from another problem's trace or from the uniform vocabulary land at or below chance in all
five settings. In the best setting the control's alignment is +0.0262 +/- 0.0099 and 51 +/- 27 percent of it is the
beyond-depth remainder, so roughly half the descent is not a restatement of "more tokens is better". When the original
policy resumes, every arm descends again within about a hundred tokens, and every arm's post-window alignment is
70-125 percent of control. But they do not perform equally: another problem's fluent reasoning and random tokens cost
0.08 accuracy while higher-temperature sampling matches control, and the latent distance to nearby unperturbed
trajectories separates them cleanly - temperature noise is forgotten, wrong-topic and out-of-support tokens leave the
state permanently displaced.

**The vocabulary is the knob.** Scoring each step by the phrase it contains, some sentence-openers move the state up
the gradient on most steps (a re-planning phrase climbs on 71 percent of its steps) and others move it down (a
committing phrase descends on 80 percent). Inserting those phrases at random sentence starts in held-out problems
reproduces the sign: 44 of 47 for the largest model, 15 of 19 for each of the others, with every climbing phrase
still climbing and every flip a weakly-descending one; a control insertion matched on how surprising the edit is
(-6.4 against -6.5 nats per token) rules out "any edit pushes the state down".

**Speed does not work, and the paper says so.** The speed field looks visually like the error field, and this is
exactly the trap: depth alone predicts log speed with out-of-sample R-squared of 0.80-0.91 and adding the error
field changes it by at most 0.001. The raw hidden-state speed is useless by comparison (R-squared from depth of
0.02-0.09), which is what licenses the cache-level coordinate. So the flow has one property of energy descent
(direction) and not the other (slowing near minima), consistent with models that overthink rather than stop.

**The interventions pay.** Eight orthogonal latent perturbations at the start of generation raise pass@8 and answer
diversity above a temperature-sampling baseline and above most of ten competing diversity methods, though at a cost
in pass@1 (0.847 to 0.758 on the largest MATH-500 setting) and in token budget. A delta sweep shows the trade is
monotone: diversity rises from 2.38 to 4.12 while majority-vote accuracy falls from 0.656 to 0.531 as the
perturbation grows.

**RL sharpens the landscape.** Over four GRPO checkpoints the number of basins per problem falls from 3.00 to 2.52,
the share of final states landing in one rises from 55 to 68 percent, pass@1 rises from 0.374 to 0.773, and median
reasoning length falls from 2,632 to 1,496 tokens.

## Limits and open problems they name

The encoder is the load-bearing instrument and it is only approximate: closure residual is 0.20 for the smallest
model but 0.42 and 0.43 for the two 4B models, and reconstruction error is 0.55 and 0.52 for those two against 0.08
for the small one - so the coordinate is much tighter on the model where results are reported most, and the paper does
not run the alignment analyses under the loose encoders' ceiling. The authors report that regenerating from a
reconstructed cache reproduces the exact answer at about the rate of a random resample, and they respond by never
replacing the cache - interventions add a decoded difference to the true cache instead. Closure is tested only out to
512 tokens. Basins are defined geometrically (connected regions in the bottom 20 percent of a smoothed field over the
top two principal components, fields with range under 0.15 treated as flat), which is a definition that scales with
the choice of smoothing. The RL section is a single model, four checkpoints, 32 problems, and the basin count move is
small (3.00 to 2.52) relative to its own variation across problems. Whether the feedback controller is actually
wired up is left open, and the paper says so.

## What we take from it

**(1) A reusable validity battery for any compressed state.** The closure residual is the cleanest piece of
measurement design in this paper and it transfers directly to our probes: take two states that are close in the
candidate coordinate, roll the true system forward from each, and ask whether the divergence is nearer the
sampling-noise floor (two resamples of one prefix) than the unrelated-state ceiling. A coordinate that scores 1 there
is not a state, no matter how good its reconstruction looks. Mechanical rule for us: **before any dynamics claim on a
learned coordinate, print the normalised closure residual with both reference curves, and state the horizon.**

**(2) The continuation loss is a general lesson about what to preserve.** Reconstructing an internal object is not
the same as preserving the information that steers the future, because compression discards by norm rather than by
relevance. Any autoencoder we build over internal state should be scored on what the model does next from the
decoded state, not on what the decoded state looks like.

**(3) Split a directional statistic against the confound that would trivialise it.** The depth-versus-gradient
decomposition is the template: the confound here is that more tokens always lowers error, so a "descent" finding is
vacuous unless the component collinear with the confound is subtracted and the remainder reported with an interval,
and the paper makes the subtraction generous to the confound. Our probe-drift and ablation-direction statistics should
be reported the same way. This pairs with the 1197 entry's between/within split - same move, different confound.

**(4) A negative result stated as a defeat is worth more than the positive one.** The speed prediction fails and the
paper reports the failure with the exact regression that kills it (delta R-squared of at most 0.001 over depth).
Mechanical rule for us: **when a component of a dynamical account fails, report the R-squared from the confound alone
next to the R-squared from confound plus the claim, because that pair is what distinguishes a null from an untested
claim.**

**(5) Per-experiment causal tests at two levels.** Token injection tests the claim about the *policy's* role in the
flow; the phrase insertion test, with an equal-surprisal control, tests the claim about *content*. Two different
interventions for two different arrows in the same story is the model to copy - and the utilisation test (does the
understanding buy pass@k) is the third.

**(6) A warning for our own harness.** Hidden-state speed showed none of the structure the cache coordinate had
(R-squared 0.02-0.09 against 0.80-0.91). A result obtained on a single last-token residual stream may be measuring an
artefact of the choice of summary, and this paper's own diagnosis - that the next-token objective only needs the
current hidden state to carry what predicts the next token - is a concrete reason to prefer full-prefix summaries for
"what the model will do later" questions.

## Tags

unit: layer | whole-model
form: causal-abstraction | program
method: probing | decomposition | ablation | steering | other
eval: patching | prediction/simulation | downstream-task | faithfulness
goal: understanding | control/editing | science
