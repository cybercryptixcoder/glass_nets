# A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes

- **Key:** arxiv-2612.02867
- **Authors / organisation:** Yicun Wu, Tianyang Gu, Shuren Xia, Jorge Ortiz; Rutgers University (New Brunswick), with one independent researcher
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02867
- **Kind:** paper
- **Read from:** full text (arXiv HTML v1; S1-S7, Appendix B.1-B.21 with Tables 1-15; figures used through captions and the prose and tables restating them; References read for structure only)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Hybrid reasoning models such as Qwen3 expose a thinking and a non-thinking mode, and the choice is made
by a chat template or a system setting rather than by anything inside the forward pass. The authors ask
whether the mode can be selected from inside instead: whether a short write into one residual stream at
the start of a reply is enough to make a non-thinking model behave like a thinking one for the whole
reply that follows. They want two things at once — a control result (a behaviour switched by an internal
intervention, after the intervention has ended) and a reading (a decomposition of that intervention into
parts whose labels say what the pieces mean). For us the goal is squarely the workshop's: a behaviour
is predicted and then changed by touching an internal direction, and the paper is unusually careful about
the second half — the write is validated against a closed set of cheaper explanations that all cost about
the same.

## What they studied

Eleven instruction-tuned models in six families: Qwen3-0.6B / 1.7B / 4B / 8B / 14B, gpt-oss-20b (a
mixture-of-experts model whose effort is set in its system prompt), SmolLM3-3B, DeepSeek-R1-Distill-Qwen-7B,
Nemotron-Nano-8B, Gemma-4-12B-it, and three newer Qwen models (Qwen3.5-4B, Qwen3.5-9B, Qwen3.6-27B).
The unit of analysis is a **direction in the residual stream at one layer** — first the dense
thinking-versus-non-thinking contrast (a mean difference of states over reply tokens 1-32), and then its
component inside a **Jacobian lens**: the pretrained linear map from a layer's state to the final-layer
state, whose pull-backs of centred unembedding rows give one vector per vocabulary token. The data are
competition and textbook mathematics (MATH levels 4-5, GSM8K, BBH, OlympiadBench with integer answers,
AIME 1983-2026, two recent-problem sets from MathArena and BeyondAIME), plus four unselected general
benchmarks (MMLU-Pro, ARC-Challenge) used to check that the gain is not an artefact of failure-selected
items.

## How they did it

1. **Build the contrast.** For fit prompts (19 for Qwen3-14B; 891 for the 8B and 4B fits, drawn from
   GSM8K and two BBH tasks and never evaluation items), take a sampled reply in each mode, run it back through the model, and
   average the layer-`L` state over reply tokens 1-32 in each mode. The contrast `r_L` is the mean
   across prompts of thinking minus non-thinking. Template tokens are excluded from the eligible
   vocabulary so the sparse fit cannot spend its directions on ` thinking` and newlines.
2. **Decompose it in the lens.** Each eligible token `t` gets a lens vector — the centred unembedding row
   pulled back through the transposed Jacobian, unit-normalised. A greedy nonnegative pursuit picks 25
   of them and refits nonnegative weights, giving `d_J`; the leftover is the non-J-space part.
3. **Write.** During non-thinking generation, add a fixed dose (a multiple of the median non-thinking
   residual norm at the fit prompts) times the unit direction to the layer-`L` state at the current
   position, only on decoding steps 0 to `w-1`. The write stops and is not refreshed; the written states
   stay in the key-value cache.
4. **Controls, matched in the same batch.** Equal-norm random lens vectors carrying the fitted
   coefficients in permuted order; a Gaussian random direction; the non-J-space component; the dense
   contrast written at its own dose; and, cheaper than any of those, a **text** baseline — force the
   first nine generated tokens of the steered output (`replay`), or a fixed opener sentence, and then
   generate with no write at all.
5. **Selection and confirmation split.** Layer, dose and window are chosen on development items by a
   written rule (most accurate configuration that beats both random controls with at most a capped share
   of degenerate outputs; second, most token-efficient above 80% of that accuracy). Confirmation runs on
   untouched items with three seeds; several runs have their items, arms, tests and analysis fixed in
   writing before any item was screened.
6. **Loosen the scaffold at the end.** The main 8B runs finish long outputs in vLLM from the exact
   prefix without the write, which means steered token counts are a floor rather than an estimate and the write is re-created over
   forty handed-off outputs as an exploratory check.

## What counts as an explanation here

A **direction plus a labelled decomposition**: one vector per token, twenty-five of them fitted to the
reasoning-mode contrast, and a subset of four whose tokens read as reasoning or self-talk words and
which, written together, reproduce the whole effect. It is explicitly partial — the authors say the
result does not establish a unique or complete representation of reasoning, and on Qwen3-14B they
concede that at the layer where the effect is strongest the lens component holds only a small part of
the contrast's squared norm, so the result there is direction-specific steering more than a lens
reading. It predicts: the direction taken from one model's lens and rebuilt in another Qwen3 size
steers the second about as well as its own, and the same contrast write, with no lens at all, works on
five further models from four families. What it does not do is predict, before the write, which
individual problem will be rescued — nobody in the paper scores a per-item forecast.

## How they judged success

Primary metric is **rescue accuracy** — the share of problems solved on which the non-thinking mode
fails in a screen over several samples and the thinking mode succeeds — with **guard accuracy** on
problems the non-thinking mode already solves, and **median generated tokens** reported separately so
that a length change cannot masquerade as an accuracy change. Secondary: gap closed (the gain divided
by the thinking-minus-non-thinking difference), the share of non-degenerate rescue outputs containing at
least three self-check markers after token 512, and accuracy on failure-unselected benchmarks. Inference
is a sign-flip test over items on each item's mean across seeds, intervals from an item bootstrap, and
Holm correction within each family; non-inferiority is tested against a margin fixed in advance;
gpt-oss effort comparisons use an exact McNemar test. Selection rules, item sets and decision rules are written before the runs in the name, and
claimed gains are hand-checked in bulk (all of them, or twenty per write), with a language-model reader
added after the run that is blind to arm and to the scorer's verdict.

## What they found

**A short write with a long tail.** On Qwen3-14B the 25-vector lens component written for 33 decoding
steps at layer 28 raises rescue accuracy from 0.067 to 0.742; on Qwen3-8B, written for 9 steps at layer
15, from 0.094 to 0.700. Both beat the equal-norm random lens vectors and the random direction by about
half a point of accuracy in the aggregate (per-run differences between +0.522 and +0.575, all Holm
p below 1e-4), while the same random controls solve at or near the unsteered rate. After 512 generated
tokens, 96% (14B) and 93% (8B) of the non-degenerate rescue outputs still contain at least three
self-check markers, against 3% and 1% without the write, and median lengths on rescue items go from
1,552 to 5,901 (14B) and 1,322 to 5,067 (8B). On development items for the 14B, the lens component
solves 30 of 57 item-seed runs against 12 for the non-J-space component, 7 for random lens vectors and 5
unsteered.

**The effect is not an artefact of a failure-selected item set.** On 362 OlympiadBench problems with
integer answers, chosen by answer format independently of model performance, a pre-specified three-seed
run lifts Qwen3-14B from 60.9% to 80.8% (+19.9 points [+16.1, +23.7]); thinking solves 84.3% and the
dense contrast write 81.5%, so the write trails full thinking by 3.5 points while costing less, and it
leads thinking cut at 3,072 tokens by 6.5 points. The 8B write lifts the same set from 58.5% to 70.1%
(+11.6 [+7.7, +15.6]) — but its other two pre-specified tests **fail**: it is not separated from a fixed
nine-token opener (+2.2, Holm p = 0.30) and it is 1.4 points below the dense contrast write (Holm
p = 0.33). On 1,500 problems drawn from MATH, MMLU-Pro, BBH, ARC and GSM8K without reference to the
model's performance, the unchanged 8B write gives 0.876 against 0.846 (+0.030 [0.012, 0.049]), with
the gain on MATH (+0.070) and MMLU-Pro (+0.100) and none on the other three.

**Breadth.** With no lens fit at all, a contrast from five everyday non-mathematical questions, written
on five models from four families, adds 32-42 points on each model's rescue set, and in every case
clears the random direction by 25 to 53 points while recovering 46-71% of the distance to thinking;
Gemma-4-12B-it gains 11.3 points.
Three newer Qwen models whose non-thinking answers are already 7,000-11,200 tokens long gain little
(+9.4 [+0.0, +18.8] on the 9B, +8.8 [-5.9, +23.5] on the 4B, +4.7 [-4.7, +14.1] on the 27B) and none is
significant — and the lens readout of the 9B and 27B direction is weaker, with 5 of 63 thinking words in
its top 100 against 9-16 on Qwen3. On gpt-oss-20b the contrast write moves low effort toward medium
effort: +0.422 [0.34, 0.51] and +0.389 [0.317, 0.464] on two disjoint untouched sets, at near-medium
length, and added on top of medium effort on 140 AIME problems it lifts 57.9% to 72.9% against 77.1%
for high effort. A signed 300-vector fit, not the 25-vector nonnegative one, is what works on gpt-oss;
the 25-vector component reaches cosine 0.21 with the 48-item contrast there and rescues nothing.

**The decomposition.** On Qwen3-8B, four of the twenty-five lens vectors are tokens that read as
reasoning or self-talk (`␣pensar`, `んです`, `trying`, `じゃない`); they carry 22% of the coefficient
mass and 77.6% of the norm. Written jointly at their size inside the full direction they reproduce it —
0.708 against 0.700 on confirmation items, 0.426 against 0.407 on a fresh set — while the other
twenty-one gain 0.192 and 0.181. Which four matters: shuffling the readable
weights onto four non-readable fitted vectors yields 0.144, and the four non-readable lens vectors that fit the same direction best yield 0.344. Two pre-specified runs are non-inferior at a 0.10 margin, and two further fresh sets repeat the
split to within +0.02 and -0.05.

**The cheap explanations that were closed off.** Fit from 100 everyday questions instead of mathematics,
the direction loses nothing (-0.013 [-0.079, +0.054]); five questions suffice (0.696 against 0.108, with
guard accuracy unchanged). The direction transfers between Qwen3 sizes when rebuilt in the target's lens
(+0.550 from 14B into 8B, as good as the 8B's own). Two prompt instructions do nothing on their own
(0.000 and -0.022). A replay of each steered output's own first nine tokens, with **no write**, recovers
about two-thirds of the gain that the re-created write shows (+0.140 [+0.091, 0.189] behind the write, but +0.389
over unsteered in the dedicated run; 0.66 [0.52, 0.82] of the gain), and a fixed nine-token opener
recovers 58-70% of it — the write beats that opener by +0.111 [+0.039, 0.183] on one run and is level
with it on OlympiadBench. A per-token closed-loop controller does no better than unsteered generation;
four published steering methods adapted and tuned over six configurations each give no gain or lose
points. Taken together, the write's advantage over a text cue is real but small, and the text cue is
where most of the length change lives.

## Limits and open problems they name

Most experiments select non-thinking failures and test mathematics, so the gains on unselected
benchmarks are 3-4 points and uneven; some evaluations are single-seed; the OlympiadBench release used
carries no problem years, so gains cannot be separated from memorisation; the 8B write spends roughly
two-thirds of what thinking spends in tokens and remains 11 to 16 points short of thinking; a fixed opener recovers 58-70% of its gain,
and budgeted thinking matches the write on general problems; the full contrast, written at its own
best dose, steers as well as the lens component on the 8B, so the lens adds a reading rather than extra
effect; at the 14B layer where the effect is strongest the lens component accounts for just 15.7% of the
contrast's squared norm; and the authors say plainly that reasoning is not shown to have a unique or
complete internal representation here. The authors flag it as unknown whether any single vector is sufficient or necessary, and what
mechanism sustains a trace so far past the end of the write.

## What we take from it

**A write into one layer that ends and is never refreshed can still hold a behavioural mode for
thousands of tokens — so a state change is not just a momentary nudge, and the persistence has to be
measured rather than assumed.** The natural claim of a steering result is "the direction matters"; this
paper measures something stronger and cheaper to check: the write occupies decoding steps 0-8 and the
mode survives for a median of five thousand generated tokens, with self-checking markers still 93-96%
present long after the last written state. It also measures the contrapositive: the same model tolerates
a 33-step write on 14B but degrades on 8B under the stricter scoring rule, so a longer write is not a
safer write.

**The reusable instrument is the ladder of cheaper explanations, all matched to the write.** Every
alternative in the paper is a thing that could have produced the effect without the internal
intervention: random direction, permuted coefficients, non-J-space residue, the dense contrast at its
own dose, the same model with the first nine tokens forced, a fixed opener sentence, two zero-shot
instructions, four published steering recipes tuned the same way, and a closed-loop controller. Several
of these are *not* killed — the opener recovers most of the length change and on the 8B's OlympiadBench
run erases the difference entirely. Our rule: **any intervention result we report carries its
output-side twin (what the same text prefix achieves with no intervention) beside the internal effect,
because the answer to "did the model's state do this" can be "no, the first sentence did".**

**Which input drives the direction matters more than how many inputs.** Five everyday questions, none
mathematical, fit a direction that steers as well as a 891-prompt mathematical one, and fit prompts
produce directions that transfer between model sizes. For a per-input read this is the important
negative result for the folder: the direction is a property of the two modes, not of the task content,
so a probe built from it cannot tell us which problem needs it — it only moves the whole distribution.

**Tags:** unit: direction, layer | form: direction, steering | method: steering, decomposition, probing |
eval: ablation, downstream-task, benchmark | goal: control/editing, understanding

## Relation to entries already in this folder

Read as the folder's first **two-sided** per-input-relevant result: run 1303's entry demanded that a
readout be moved and fail to move behaviour before being called a witness; this entry moves a readout,
shows the behaviour moves, and then asks what *else* would have moved it. It is the matching case to
that entry's null: there, localisation was writeable without being load-bearing; here a direction is
load-bearing without ever having been claimed as a unique readout of the behaviour, and the authors say
so. The persistent-write finding also bears on run 1302's forgetting predictor, where a small
post-training update reshaped behaviour for a whole run — both are cases where a perturbation made
during a short window has effects much larger than its size, and neither paper measures whether the same
perturbation decays with context length.
