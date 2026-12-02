# Can We Tell What GRPO Post-Training Added? A Cross-Scorer Study Across Math and Code

- **Key:** arxiv-2611.41522
- **Authors / organisation:** Masoud Fetanat (UNSW Sydney)
- **Date:** 2026-11-30
- **Link:** https://arxiv.org/abs/2611.41522
- **Kind:** paper (NeurIPS 2026 PTA workshop)
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Post-training claims are almost always stated as a *gain*: the trained model's score minus the base
model's score, under one grading rule. But grading is itself a design choice — string equality, a numeric
tolerance, a unit-test run, or a language model as judge — and two scorers can disagree about the same
saved answer. The paper asks a narrow measurement question that the wider RLVR literature leaves open:
if you hold the answers fixed and vary only who grades them, do the graders agree on how much a model
improved, and on which trained checkpoints are better? It is a step toward knowing when a reported
post-training effect is a fact about the model rather than a fact about the instrument that read it.

## What they studied

One base model, Qwen-2.5-7B-Instruct, trained with GRPO under five reward designs in each of two domains
(math, code). The unit of analysis is not a neuron or a direction but a **checkpoint's score under a
scorer** — a cross-scorer Pass@k matrix. Evaluation sets are MATH-500 and GSM8K-test (1819 prompts) for
math, HumanEval and MBPP-test (421 prompts) for code. Five scorers: exact match, numeric tolerance under
SymPy, code execution in a subprocess, a strong LLM judge (Qwen2.5-72B-Instruct) and a weak one
(Qwen2.5-7B-Instruct, same family as the policy, used deliberately to surface self-preference).

## How they did it

Each training run uses one reward function; GRPO samples eight completions per prompt and normalises the
group's centred rewards by their spread, with a sampled KL penalty against the frozen starting model
(coefficient 0.04), checkpoint taken at step 4000. After training, for each checkpoint and domain they
generate **32 rollouts per evaluation prompt once** and grade that single set of answers with all five
scorers, so every comparison sees identical generations and only the grader changes. Pass@32 is the
fraction of problems where some scorer accepts at least one of the 32 answers, with Pass@1 and Pass@8
reported secondarily. Cross-scorer agreement on the ranking of checkpoints is scored with Kendall's tau;
the authors pre-registered tau below 0.5 as the disagreement threshold, and pre-registered a
Reward-Type Hackability Index with fixed weights. After the first analysis, an audit of their own
code-execution scorer found four defects (a test function defined but never called, APPS tests stored as a
dead literal, partial credit binarised at 0.5 and counted as a full pass, and candidate code able to return
an object with an unconditional equality method) — each of which can only manufacture a false pass. They
fixed all four, then chose **not** to publish corrected execution numbers, because a later revision of the
same verifier added a quarantine rule their cached rescore predates. Consequently the three checkpoints
trained against the broken harness are dropped, and all code-domain trained-checkpoint numbers come from
the two judge scorers only. A separate appendix study of two pretrained models adds k = 128, a hardened
execution harness with checksums, and a benchmark-split decomposition of the judge-versus-execution gap.

## What counts as an explanation here

Nothing internal. The object of explanation is the **measurement**, not the network: a scorer-invariance
statement — "this gain is what the model added, because five instruments that disagree about individual
answers report the same gain" — plus a headroom accounting that says in advance how large a gain a scorer
could even register. It is a partial, falsifiable statement about the readout, and it predicts a specific
observable: change the grader and the gain should barely move, unless the grader's baseline is near the
ceiling, in which case it should move unpredictably.

## How they judged success

Kendall's tau between scorers over the eight math checkpoints, with a 5000-resample bootstrap **over
checkpoints, not prompts**; the across-scorer spread of each checkpoint's measured gain; Pass@k at
k in {1, 8, 32}; judge-versus-execution gap pooled and split by benchmark; 95 percent bootstrap intervals
over the 164 HumanEval prompts for the HumanEval gap; and named controls — a hardened harness that passes
every reference solution and fails every negative control, and a rewording of the MBPP prompt that adds
the expected function name.

## What they found

Math behaves as a clean negative control: every one of the seven trained checkpoints improves under every
one of the five scorers, by 0.284 to 0.332 Pass@32, and the five scorers' gain estimates for a single
checkpoint span only 0.0088 to 0.0110. All ten cross-scorer tau estimates on math exceed the
pre-registered 0.5, with a minimum of 0.764, but the bootstrap lower endpoints run from 0.292 to 1.000 and
four of the ten intervals include 0.5, so the authors read the table as descriptive agreement rather than
confident association. The base model scores 0.6146 to 0.6465 depending on scorer, leaving 0.35 to 0.39 of
headroom. Code is the opposite: both judges score the base model above 0.95 (0.9596 and 0.9549), leaving
0.040 and 0.045 of range, and the three judge-trained checkpoints show gains of only 0.0024 to 0.0143. The
two judges rank those checkpoints differently — the strong one ties the two same-reward seeds at 0.9667
while the weak one separates them at 0.9596 and 0.9691 — and the ordering also changes with k, with every
reordered difference at most 0.002. Because per-prompt judge verdicts were never cached, no paired
uncertainty exists, so the authors explicitly decline to certify a code improvement. Two pre-registered
tests are reported as **not evaluable** rather than substituted. The separate pretrained-model study finds
the pooled judge-execution gap of 0.52 to 0.54 is almost entirely an MBPP artifact: that prompt set omits
the function name the tests call, so about 94 percent (Qwen) and 87 percent (Llama) of failing MBPP samples
end in a NameError on the expected name; renaming after the fact shrinks the gap to 0.119 and 0.112, and
adding the name to the prompt lifts MBPP Pass@128 from 0.125 to 0.794 for Qwen and 0.167 to 0.817 for
Llama. On HumanEval, where the signature is given, the strong judge still exceeds execution by 0.055 to
0.092.

## Limits and open problems they name

The retained code comparison is one base model and three checkpoints; no code improvement is established;
the math rank-correlation intervals resample checkpoints and so leave prompt-level uncertainty unmeasured;
the original per-prompt judge verdicts are permanently unavailable, so no paired interval for the code
gains can ever be computed from these artefacts; and the checkpoint replay mismatch (63.0 and 66.9 percent
non-parsing output on replay) is unresolved, so every trained-checkpoint number rests on cached
generations. They also withdraw an earlier prompt-overlap argument outright — its null assumed changes are
spread uniformly across prompts, when a binary Pass@32 change probability is near zero for prompts that
almost always or almost never pass, and its direction factor is forced rather than informative.

## What we take from it

Four things. **(1) A measure, and it is the one our own probes lack:** a readout claim should be scored by
**invariance across instruments that disagree at item level**. The paper shows the two cases are separable
— five scorers that disagree about individual problems report the same aggregate on math, and two judges
that never disagree about the *existence* of a gain still disagree about the *ranking* on code. So item-level
and aggregate-level agreement are different quantities and only the second licenses a claim about the model.
**(2) A precondition, computable before anything is trained:** headroom. Base score 0.9596 leaves 0.040 on
the scale; a 0.0095 seed-to-seed spread is about a fifth of that range. Every readout we fit on a model
that is already near ceiling is measuring noise, and the base score for each instrument can be printed
before the intervention is run. **(3) A warning about our own tooling**, the sharpest in the folder:
four defects in the authors' own scorer, each of which could only inflate accuracy, one of them a candidate
object that can declare itself equal. Their response is the model for us — audit the scorer with negative
controls, report which numbers are withdrawn and why, drop the checkpoints whose training signal went
through the broken path, and refuse to publish a "corrected" number that is already one revision stale.
**(4) A reminder about benchmark specification:** a 0.52 gap in aggregate agreement was almost entirely one
missing line — the function name — in one prompt set. Before attributing a judge-versus-execution gap to
the judge, check what the prompt actually specifies.

## Tags

unit: whole-model
form: description
method: other
eval: benchmark
goal: evaluation-of-methods
