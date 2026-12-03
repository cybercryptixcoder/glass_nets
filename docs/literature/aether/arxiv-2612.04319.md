# Generative Curriculum Learning

- **Key:** arxiv-2612.04319
- **Authors / organisation:** the arXiv listing gives no author line on the HTML build read here; acknowledgements thank a named editor and the DatologyAI team, and the paper thanks collaborators there for exposition
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04319
- **Kind:** paper
- **Read from:** full text (v1 HTML; S1-S7, all six main tables, and Appendices A-G including every full per-seed table)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Curriculum learning - training on data in a chosen order rather than at random - works well in reinforcement learning, where the agent's own rollouts show what it is ready to learn, and is notoriously unreliable in pretraining, where the order has to be fixed before the run starts. The authors want to know whether the inconsistency comes from the *ordering method* or from the *data* it is asked to order, and they want a construction in which "difficulty" is a property the corpus was built with rather than a score inferred afterwards. The larger goal is a pretraining data pipeline where difficulty can be controlled as deliberately as quality.

## What they studied

Target models are Qwen3-0.6B and Qwen3-1.7B trained from random initialisation at 1 billion and 10 billion tokens, three seeds per condition (six at 1.7B for the two conditions compared most). Four corpora: DCLM general web text, MegaMath++ mathematical web text, Math-Synth (synthetic mathematics generated with per-grade rubrics from grades 1 to 7), and Code-Synth (synthetic programming exercises over four parts of an introductory course). The unit of analysis is the training **order** - ordered groups of documents plus the schedule that presents them - with the document set held fixed across conditions.

## How they did it

Two ways of building groups. The first scores an existing corpus and sorts it: length, compression ratio, perplexity under a frozen reference model, and a weak-versus-strong perplexity-difference score, into ten groups (two for the preference method). The second generates the groups: a rubric per stage rewrites each source example into that stage's version, so the stage label exists by construction rather than being inferred. Schedules are uniform sampling, sequential (one pass in order), reverse (the same phases backwards), interleaved (the progression repeated over ten cycles), and a "uniform ending" variant that holds back one fifth of the data for a uniform final phase. Document sets, initialisation and phase lengths are held equal across conditions, and every method is scored as a paired difference from uniform sampling on the same seed. A grade-level ablation trained one model per grade on ~1B tokens to choose the grade range, and a 50/50 Math-Synth plus DCLM mixture checks whether the order effect survives when only half the corpus is generated.

## What counts as an explanation here

Not an explanation of a network - a corpus-level construct. The claim is that a document score does **or does not** pick out the progression the corpus possesses, and the evidence for "does not" is a monotonicity test: the Spearman correlation between each score and the true grade over a sample of documents. The explanation of the DCLM-versus-MegaMath++ split is a hypothesis (the same score tracks different properties in different corpora) stated as such, not measured.

## How they judged success

GSM8K and MATH-500, both average-over-eight-samples and at-least-one-of-eight, 1-shot, scored on the first answer; ARC-Easy and PIQA 5-shot for the web corpus; HumanEval+, MBPP+, HumanEval Pro and MBPP Pro at twenty samples for code. Every comparison is a paired difference from uniform on matched seeds with a paired standard deviation, and every full per-seed table is printed.

## What they found

The same method does not travel. Score-based curricula help on mathematical web text (compression interleaving: gains of 5.3 to 7.3 points under the eight-sample average, up to +7.3 at the larger model) and hurt on general web text (+5.3 and +6.0 at the two sizes on one corpus versus -5.8 and -7.8 on the other, sign consistent across all three seeds) - a method that helps by six points on one corpus and costs the same on another. None of the four scores recovers the generated grade ladder: the best of them correlates 0.60 with grade, the next two 0.35 and 0.21, and the two reference-model losses 0.06 and 0.02, so five plausible difficulty scores all mislabel the corpus the authors built.

Generated order, by contrast, is consistent and directional. Sequential grade order beats uniform at both sizes and both budgets (at 10B: +5.1 points MATH-500 and +3.5 GSM8K at 1.7B, winning on all six seeds); reversing the same groups, phases and mixture drops below uniform (-3.1 and -2.5 on MATH-500 at 1BT). Without background mixing the gap widens (+5.3 to +7.2 forward against -1.8 to -4.7 reversed). The gain accrues late: the ordered model trails by 6.0 points at 2B tokens and leads by only 4.0 at 8B before finishing 5.1 ahead, so a run stopped early would have read as a failure.

Three controls the paper runs matter more than the headline. Lower-grade data is not redundant padding: training on grade 7 alone matches the ordered run on the harder benchmark inside noise but falls 1.1 points below uniform on the easier one, so the ladder contributes the other 5+ points. A progression beats more data at the target level: at a fixed 2BT budget, one pass of grades 1 through 6 then grade 7 matches 2BT of distinct grade-7 data on the harder benchmark and gains 3.3 points on the easier one, while repeating grade-7 data is the worst option. And the gain is not recency: ending on a uniform mixture of a held-back fifth still gains 4.8 and 3.7 points on GSM8K, though the MATH-500 advantage halves.

## Limits and open problems they name

Two progressions (school mathematics, introductory programming), models to 1.7B parameters, 10B tokens, and fixed schedules whose phase lengths were chosen in advance; larger models, other domains and schedules that adapt during training are called open. The explanation for the corpus split is offered as a possibility and explicitly not measured. One asymmetry the paper reports but does not resolve: on the generated corpus, compression order works better **reversed** than forward, which is the opposite of what the grade order does with the same schedule machinery.

## What we take from it

A **method and a warning** for the folder's central question. The method: when the property you want to order cases by (difficulty, fragility, importance) cannot be scored from the artefact itself, build the cases so the property is a label at construction time, and then test whether your score recovers it - a monotonicity correlation against the known label, computed before any training. The warning is the sharper half: five plausible scores on a corpus literally constructed along a difficulty axis achieved correlations of 0.60 down to 0.02, so a probe quantity that is *monotone with the thing it is supposed to measure in principle* can be nearly uncorrelated with it in practice. For us that is a cheap pre-flight test we can run on any probe feature meant to track a per-input property: sort inputs by the feature, correlate the ranks with the known ordering of the property, and report the correlation rather than the sign of the downstream effect. The reversal result is the second usable warning - the same schedule rewarded the reversed score on a different corpus, so a direction found on one distribution is not a property of the method.

## Tags

unit: whole-model
form: probe
method: other
eval: downstream-task
goal: understanding
