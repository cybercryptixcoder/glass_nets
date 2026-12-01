# Validation and Simulation Catch Different Errors: Four Levels of Evaluation for LLM-Generated Circuits

- **Key:** arxiv-2609.26830
- **Authors / organisation:** Ali Hedayati Pirouzan (single author; affiliation not stated on the abstract page or in the text I read)
- **Date:** 2026-09-21
- **Link:** https://arxiv.org/abs/2609.26830
- **Kind:** paper
- **Read from:** full text (HTML build v1: abstract, S1-S9 including Scope, Conclusion and Reproducibility, Appendix A; references skimmed for attribution only). No figure was inspected as an image; every number is from prose or a printed table cell.
- **Relevance to us:** 2 (useful)

## What they wanted, and why

This is not an interpretability paper at all: it is a methodology paper about evaluating a language model's *outputs* when those outputs are circuits, machine-checkable at several independent levels. The author asks whether structural validation and simulation detect the same defects, because if they do, reporting one is enough; if they do not, then evaluating a generated artefact by whether it runs misses a distinct class of error. The concrete system is a pipeline that has the model emit a typed circuit representation which is then validated and compiled to SPICE, so the paper needs to know which of its stages is doing the work.

It reads here because the question is ours in a different domain. We build white-box accounts of model behaviour and check them by intervening and observing; this paper's entire argument is that checks believed to be nested are not, that a check can pass while the behaviour is wrong, and that a hidden layer of agreement has to be measured in both directions rather than assumed. The device - four levels, each named for what it measures, evaluated on the same sample, with a paired ablation of the machinery that targets one level - transfers directly to how we should grade a circuit claim.

## What they studied

Artefacts, not models' internals: 150 circuits over 20 categories (37 easy, 65 medium, 48 hard), exercising 34 of the 38 component types in the author's typed interchange format, asked for in three languages (78 Persian, 51 English, 21 Spanish) with 21 parallel triples that describe the same circuit in all three. Two arms both answer all 150 circuits: a pipeline arm on gpt-4o-mini through CIR, and a baseline arm on the same model asked for a SPICE netlist directly. A second, stronger model appears only in an appendix as a non-primary contrast. The unit of analysis is one generated circuit, and it is scored at four levels: schema validity, topological validity, backend executability in ngspice, and component-set agreement.

## How they did it

The pipeline is a ladder with two deterministic rungs and one model rung: emit a candidate representation, canonicalise invalid component types (before schema check, since an invalid type leaves no object to repair), validate against the typed schema, canonically rename the inferred ground node, run topological checks (ground present, pins connected, no shorted sources), send remaining violations back for a bounded model repair loop, then emit to a backend. Circuits without an electrical model are tied to ground through a very large resistance rather than dropped, so neighbours are not left floating. The model emitter refuses to emit a netlist referencing a subcircuit it never defined - an invariant the paper later shows removes the baseline's single largest failure class by construction.

Two design decisions carry the methodology. First, **every arm answers the same 150 items and no model failover is allowed**, so a number can be attributed to the model it names. Second, the ladder ablation does **not** disable rungs and re-generate (which would draw a fresh sample and mix the rung's effect with sampling noise): on a stratified 45-circuit subsample the circuit is *recorded* at each rung and all snapshots are replayed offline through the identical emit-and-simulate path, so every arm is paired at the item level. The subsample is proportional by difficulty and reproduces the full-arm rates closely, which is the check that it is not an easy slice. Offline replay of 135 recorded snapshots matched the live traces with zero disagreements. The paper is also explicit that one rung is not ablatable: without type canonicalisation nothing parses, so the "no deterministic step" arm is really "no ground inference, no repair".

To measure what a silent failure *costs* rather than asserting it, the author builds the smallest circuit exhibiting the defect - a two-resistor divider - and prints both netlists in full. No model is involved at any point.

## What counts as an explanation here

Nothing is claimed to be explained in the mechanistic sense. The artefact the paper produces is a **four-level evaluation protocol** plus a diagnosis of the disagreement between two of its levels, each failure class named with the diagnostic that identifies it. It is deliberately partial: component-set agreement is named for what it measures and is explicitly *not* functional correctness; topological validity is stated to guarantee neither physical validity nor simulation success. Predictiveness is narrow and honest - the paper predicts (and shows) that a structural checker and a simulator will diverge in both directions, and that an intervention aimed at one level moves the others by much smaller amounts.

## How they judged success

Four bounded rates on the same 150 circuits, each with a 95% interval (Wilson intervals on the ablation subsample), and the rate by difficulty. For disagreement between levels, a contingency count in every direction (rejected-but-ran, accepted-but-refused, both failed, both passed) with intervals. For the cost of a silent failure, a two-netlist analytic sanity experiment. For the ablation, **per-circuit paired transitions** - improved, regressed - with McNemar's chi-square, rather than marginal rates. For the baseline, a paired success set on the same items with McNemar, plus an **adversarial accounting** that credits the baseline with every failure the author cannot confidently attribute to the generated netlist. Controls: the subsample-proportionality check, the offline-replay re-execution check, and the paired language triples.

## What they found

**The levels are not nested, and they disagree in both directions.** On gpt-4o-mini, backend executability (88.7%, 133/150) is *higher* than topological validity (82.7%, 124/150). Sixteen circuits (10.7%, CI 6.7-16.6) were rejected by the topological validator yet ran in ngspice with no error or warning, and 12 of those had exactly the requested component set with one terminal connected to nothing; they span 11 categories and all three difficulty levels. Seven circuits (4.7%, CI 2.3-9.3) passed validation and were refused by ngspice, all traced to one named validator defect: the floating-node check counts pins rather than DC paths, so a node between two capacitors is degree 2 and open at DC. Ten failed both and 117 (78.0%) passed both.

**The silent failure produces a confident wrong number.** In the two-resistor divider, the dangling version reports 5.00 V where the correct node voltage is 2.50 V, and the simulator is silent in both cases. The mechanism is not a solver subtlety: an open terminal carries no current, so the upper resistor drops nothing.

**A stage selected to satisfy one check moves the others far less.** Paired ablation on 45 circuits: topological validity 37.8% -> 40.0% -> 84.4% across schema-only, plus ground canonicalisation, plus model repair (+20 improved, none regressed, chi-square 18.05); executability 77.8% -> 77.8% -> 91.1% (+7, -1, chi-square 3.12, p = 0.077, which the author says this sample size does not resolve); component agreement 66.7% -> 66.7% -> 71.1% (+2). Ground canonicalisation earns one circuit of forty-five. On the full run model repair fired on 67 of 150 and reached validity on 44 of those, at 0.6 extra model calls per circuit.

**One circuit moves in opposite directions at two levels in a single repair step.** EDGE010 was topologically invalid but executable before repair, and topologically valid but not executable after: repair closed a floating node by adding a resistor, which left a behavioural source shorted, and the simulator refused it. Every node now reaches two pins - the validator's notion of connectivity - while the electrical property that connectivity stands in for is gone.

**The representation beats the direct ask, conservatively.** 88.7% executable against 47.3% for direct netlist generation, rising to 62.7% for the baseline under an accounting that credits it with every unattributable failure; paired over the same items 46 succeed only with the pipeline and 7 only without it.

**The repair ladder is a property of the model, not the pipeline.** On the stronger appendix model, schema 100%, topological 100%, executable 99.3%, component agreement 95.3%, and repair fired on 3 of 150 instead of 67. The structurally-broken-but-runs class empties out entirely because nothing arrived broken - while the validator's DC-path blind spot reproduces byte-identically on both models.

## Limits and open problems they name

The benchmark is author-constructed, so the rates are properties of this 150-circuit set; the claim is transferred only for the named failure classes. Level 4 is component-set agreement with no functional ground truth for the benchmark - it cannot tell a working amplifier from a broken one. The 10.7% is a property of that model, not a constant. The validator's limit is one identified class and is measured *before* the fix, so the figures describe the validator as deployed. The baseline is the direct ask, not the strongest non-interchange system - a longer prompt, few-shot examples or a linter would raise it, which is why the adversarial bound is printed. The ablation is 45 circuits: the topological effect is well resolved, the executability effect is not, and the author reports it as unresolved rather than as a win. The 21 language triples are small and the result is a negative one. The dataset and result files are available on request, not released. One author, no independent replication reported.

## What we take from it

**A measure, and the sharpest one in the folder for our own grading.** "It passes the check we built" is not evidence that the account is right, because our checkers and our interventions target different properties. The transferable form: *enumerate the levels at which an artefact of ours can be graded, evaluate them on the same items, and count the disagreements in both directions* - a validated account that fails the behaviour and a behaviourally correct account that fails validation are different errors, and only a two-direction count shows that.

**A method, and the cheapest repair to every ablation we run.** Record the artefact at each stage and replay the snapshots through the identical downstream path, so every arm is drawn from the same sample and the comparison is paired at the item. Disabling a component and re-generating pays for the arm in sampling noise.

**A framing that costs nothing and that the folder has been missing: name each failure class by its diagnostic.** Singular-matrix-cause versus unknown-subcircuit versus dangling-terminal tells a reader what to look for in their own system; a rate alone does not.

**A warning, and it is the most uncomfortable result here: a checker can be satisfied by the thing it was designed to exclude.** Adding a resistor to close a floating node satisfied every connectivity rule while destroying the electrical property those rules stand for. Any proxy we optimise - a faithfulness score, a reconstruction error, a KL-recovered number - should be checked for the case where it is *passed* by an artefact that no longer has the property.

**A second warning, about our own harnesses.** The author's first measurement of executability was 94.0%, five points below the published figure, because the evaluation harness requested a DC operating point for relaxation oscillators that the deployed pipeline correctly simulated in the time domain - a duplicated definition of which component types oscillate caused the divergence. The correction was larger than several of the effects the paper measures. An evaluation harness that diverges from the system it evaluates measures the harness.

## Tags
unit: whole-model
form: program
method: other
eval: benchmark
goal: evaluation-of-methods
