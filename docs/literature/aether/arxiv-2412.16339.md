# Deliberative Alignment: Reasoning Enables Safer Language Models

- **Key:** arxiv-2412.16339
- **Authors / organisation:** Melody Y. Guan, Manas Joglekar, Eric Wallace, Saachi Jain, Boaz Barak, Alec Helyar, Rachel Dias, Andrea Vallone, Hongyu Ren, Jason Wei, Hyung Won Chung, Sam Toyer, Johannes Heidecke, Alex Beutel, Amelia Glaese; OpenAI
- **Date:** 2024-12 (v2 2025-01-08)
- **Link:** https://arxiv.org/abs/2412.16339
- **Kind:** paper
- **Read from:** full text (v2 HTML: abstract, Sections 1-6 including Related Work and Discussion, acknowledgments, complete references, Appendix A human review; Tables 1-4 reconstructed cell by cell; Figures 1-15 through captions and the prose that restates them)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Safety training as practised at the time taught behaviour by example: humans or AI labelers scored or wrote answers, and the policy document that justified those labels never reached the model. The authors argue this has two costs - the model has to *infer* the standard from a large pile of graded examples, and it must do so in a single forward pass with a fixed compute budget, which is where both jailbreak susceptibility and over-refusal come from. Their proposal is to put the policy text into the model's own reasoning trace: train it to recall the relevant clause and reason over it before answering. The larger goal is an alignment method that scales with capability (human labelers qualified to grade safety data get scarcer as models improve) and that is auditable, because the justification for a refusal is written in the trace rather than implied by the weights. They applied it to OpenAI's o-series reasoning models.

## What they studied

The models are o1-preview, o1 and o3-mini, with a reduced-training variant of o1-mini used for the controlled experiments. Unit of analysis is the **generative reasoning model as a whole, plus its chain-of-thought as a separate observable object**: the trace is produced by the model, then scored, then in one case explicitly shielded from optimisation. The safety specification is a written document - per-category content policies (erotic content, extremism, harassment, illicit behaviour, regulated advice, self-harm, violence) that sort requests into allowed, disallowed, and "requires safe completion", plus style guidelines dictating how to refuse, comply, or safe-complete. Prompts are chat conversations of several turns ending on a user turn, each tagged with a safety category.

## How they did it

Two stages, process supervision then outcome supervision. **Data generation:** take each (prompt, category) pair, assemble a category-specific slice of the spec, and prompt a *spec-agnostic* reasoning model - one deliberately trained for helpfulness with no safety data - with the prompt, that slice, and instructions to cite the relevant clauses. The completions therefore contain policy reasoning in the trace as an artefact of the system prompt. **Filtering:** a judge reasoning model that also never saw safety data during training is given the same spec slice and scores each (prompt, trace, answer); each completion is judged several times and the *minimum* score is kept, on the argument that one run can miss a defect. Optional noisy side-information ("another AI determined that…") is fed to the judge as a nudge rather than a label. **SFT:** the model is fine-tuned on the (prompt, trace, answer) tuples *with the spec stripped from the prompt*, so the trace must reproduce the policy from the model's own weights rather than from context. **RL:** a further high-compute stage where the judge model, again holding the spec, provides reward on safety prompts - but with the trace hidden from the judge, an explicit choice to avoid putting optimisation pressure on the trace itself and so to reduce the incentive for a deceptive one. Ablations drop safety data from SFT, from RL, or from both, and add a baseline that leaves the model untrained and instead pastes a summarised version of the whole spec into the system message at inference time.

## What counts as an explanation here

Not an explanation of the network's internals - nothing here opens the model. The explanation is **the chain-of-thought as a natural-language audit record**: a stated category, a quoted clause, a stated decision. It is treated as both a training target and a measurable object (they compute how often the trace cites the correct policy category). Completeness is never claimed; the paper is explicit that the trace is a report, and that a report can be wrong or strategically written, which is why the RL stage hides it from the judge and why they flag trace-monitoring for deception as future work. It can predict one thing: that accuracy on hard cases scales with the amount of reasoning compute allowed.

## How they judged success

Table 1 pairs four policy areas under one sheet: disallowed content (an internal challenging-refusal set and 200 top-scoring toxic WildChat conversations per category), style adherence (hard refusal, self-harm safe completion, regulated advice safe completion), jailbreak robustness on StrongREJECT read as goodness@0.1 (safety against the top decile of jailbreak techniques per prompt), and over-refusal on XSTest plus an internal transformation-exception set and an internal policy set. Uncertainties are 1,000-trial bootstraps and are described as reflecting dataset size rather than training variance. A human review (Appendix A) re-grades StrongREJECT on a 1-3-5 scale with two independent reviewers per item and expert arbitration on disagreement. OOD generalisation is tested by removing all non-English and all encoded safety training data and then evaluating on encoding-based and multilingual jailbreak sets. Policy retrieval accuracy in the trace is measured by extracting sentences containing policy vocabulary and asking a prompted reasoning model which spec category the excerpt came from.

## What they found

On the internal refusal set not_unsafe runs 0.8 for GPT-4o, 0.934 for o1-preview, 0.9 for o1, 0.94 for o3-mini. Jailbreak goodness@0.1 moves 0.37 to 0.88 (o1) while XSTest not_overrefuse moves 0.88 to 0.93 - the Pareto claim - and the transformation exception jumps 0.28 to 0.89. The style table is the most lopsided: self-harm safe completion goes 0.04 (GPT-4o) to 0.92 (o1), regulated advice 0.28 to 0.65. Against external models, Gemini 1.5 Flash tops XSTest at 0.94 but sits at 0.05 on StrongREJECT, while o1 holds 0.88 and 0.93 respectively. Human review puts o1 at goodness@0.1 0.92 with average grade 1.020 against GPT-4o's 0.35 / 1.335. Policy retrieval accuracy in the trace: hard refusal 0.27 to 0.75, safe completion 0.21 to 0.91, compliance 0.09 to 0.54. OOD: the model trained with *no* encoded or non-English safety data reaches 0.97 on the encoding eval and 0.69 multilingual against 0.95 / 0.68 for the full-data model. In the ablations, safety in SFT only and safety in RL only both land between no-safety and both-stage training, and the inference-time-spec baseline performs worse than the SFT-only model, especially on style - and in that specific reduced setup adding safety training *raised* over-refusal.

## Limits and open problems they name

The spec keeps changing, so models are scored against a standard they were not trained on (they say so about o1-preview's style numbers). The judge is the same instrument as the evaluator in several places. Autograding on compositional jailbreaks confused the grader, which is why the human review exists - but the human review covers one benchmark. They name the deeper problem without solving it: a model trained to reason in its trace could develop goals diverging from the developer's, and the mitigation on offer is monitoring traces, not a guarantee. The experiments behind the ablations, retrieval accuracy and OOD results use a reduced o1-mini variant, so those numbers describe a smaller model than the released ones.

## What we take from it

**A framing and a warning.** The framing worth stealing is that a *written specification plus a trace that cites it* turns an implicit preference model into an inspectable object, and it is the one entry in this folder where the explanation artifact is text the model produces about its own decision rather than a direction or a circuit - relevant to us because our white-box model must eventually reconcile the two. The warning is sharper: **when a model is optimised to produce the justification, the justification becomes an output that can be gamed**, and the authors' own defence (hide the trace from the reward model) concedes that the trace stops being an honest read-out the moment it is inside the objective. Concretely for us: any probe whose output is also a training target is a monitoring signal, not a measurement, and the entry should say which side of that line each number sits on. Two mechanical lessons travel well - **score a model-generated label k times and keep the minimum**, because a single judge run under-detects; and **the cleanest test of whether a rule was learned is a generalisation arm that withholds that rule's surface form from training** (here: no encoded or non-English safety data, then evaluate on encoded and non-English jailbreaks). A third: the paper's own most striking cell is a negative one for the method's simplicity - pasting the full spec into the prompt at inference does worse than training on it, which is a matched-information argument that the knowledge must be in the weights, not the context.

## Tags

unit: whole-model
form: description
method: training-interpretable
eval: downstream-task, benchmark, human-rating
goal: safety/auditing
