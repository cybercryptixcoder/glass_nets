# Competing Event World Models: Autoregressive Generation Under Interventions on When and What to Do

- **Key:** arxiv-2612.04199
- **Authors / organisation:** Yoav Wald (Technion), Xiang Gao, Sumit Chopra (NYU), Juho Lee (KAIST), Rajesh Ranganath (NYU)
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04199
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Clinical and financial data arrive as events at irregular times, and the questions people ask about them are counterfactual and *temporal*: what changes if we start treatment a month later, or if we treat whenever a lab crosses a threshold. Standard autoregressive sequence models make such questions awkward, because the quantity they parameterise is the time of the next event regardless of which event it is. The authors want a world model of an event stream in which an intervention that changes the timing of one event type is a well-defined operation, can be evaluated for any dynamic policy read off the history, and can be sampled from in a way that scales. The larger goal is model-based off-policy evaluation: one trained model on which many policies and many outcomes can be priced without retraining.

## What they studied

Two data settings, one simulated and one real. A tumour-volume simulator (a pharmacokinetic growth model with chemotherapy and radiotherapy as two intervenable action types, an observation process that hides the volume most of the time, and treatment policies parameterised by how readily they respond to volume and how they depend on the last treatment) built to be a sequential off-policy benchmark. And MIMIC-IV in MEDS form: 246,773 patient trajectories, 83,065 event codes, timestamps binned into 74 quantile bins, evaluated on four downstream risk tasks (in-hospital death, ICU death, post-discharge death, 30-day readmission). The unit of analysis is the event type's timing mechanism; the model is a decoder-only transformer with one linear prediction head per event type.

## How they did it

They adopt the competing-risks representation from survival analysis. Each event type gets its own clock — a conditional distribution over the time at which that event would fire, given the history — and the next event is whichever clock rings first. They insist the model never conditions on the intervened event's mechanism: they show that a competing-risks representation can express any joint distribution over next time and next type, and then probe it with two axioms (an intervention cannot change what happened before it takes effect; any observable distribution must be expressible) to argue the winner is necessarily the minimum. Training maximises the log-likelihood of the observed next event, which decomposes into the density of the winning clock at the observed time and the survival terms of all the others. That decomposition is what makes the method practical at scale: only a random sample of event types needs its survival term computed per step, and the loss is rescaled to be unbiased, so an 83k-code vocabulary fits on one GPU. Ties are broken by a global ordering over event types, which they parameterise as prefix tokens learned once and re-drawn per batch; the ordering also fixes the interventional semantics, and the paper leaves it to the user to place the intervened event last. Interventions at inference are mechanical: replace one clock with the policy of interest and roll out. Identifiability is handled by an explicit assumption — every unobserved event is either irrelevant to the treatment clock or irrelevant to all the others, recursively — under which they prove the marginalised competing-risks model still recovers the true interventional expectation.

## What counts as an explanation here

A generative replacement model of the data-generating process, not a description of any internal part of a network. It is a mechanism in the sense that the intervention is local: the effect of changing one event type's clock on any other clock is zero by construction, and the paper is careful to say this is a modelling assumption (a Markovian world model), that unobserved confounding can make it a wrong world model, and that even under the identifiability assumption individual clocks should not be read causally. The explanatory content is predictive and interventional at the level of trajectories: it answers "what would f(ℋ) be under this policy" by sampling, and it is silent about which weights or units implement it.

## How they judged success

On the simulator, normalised RMSE of the predicted final tumour volume against ground truth from trajectories generated under the intervention, over a grid of prediction times, with bootstrap standard deviations. Baselines: a direct predictor that ignores the policy, fitted Q-evaluation, and a specialised effect-estimation method for irregular timing; plus a natural ablation — an autoregressive model that re-times the treatment event at generation time — and the two CEM ablations, a wrong policy and a mis-specified tie-breaking order. On MIMIC-IV, AUROC of downstream fine-tuning against four pretraining schemes and a supervised model, all on the same backbone and pipeline. Supporting checks: validation loss across thirty random orderings, effect estimates under two valid orderings, a training-set-size sweep, and a runtime and memory comparison with the plain autoregressive model at four scales.

## What they found

In-distribution, the models are comparable (0.180 for the direct predictor, 0.189 for the CEM, 0.204 for the irregular-timing baseline). Under a policy shift the pattern separates: the CEM holds at 0.189 and 0.184 on the two interventions, while the direct predictor degrades to 0.327 and the fitted-Q baseline to 0.560 and 0.707. The re-timing ablation is the sharpest diagnostic: its error rises 64% under the intervention (0.250 to 0.411) while the CEM is flat, and its in-distribution error was already worse. Both CEM ablations hurt — the wrong policy moves the estimate from 0.184 to 0.228, mishandled ties to 0.584. On MIMIC-IV the CEM is the best AUROC on three of four tasks (79.4 ICU against 77.4 for the next, 86.6 discharge, 73.1 readmission) and loses the fourth to value forecasting (86.6 against 88.2 in-hospital). The ordering is consistent: total error 0.189 against 0.184 under the swapped valid ordering, within one bootstrap standard deviation. The training-set sweep tracks the observational loss, and the runtime overhead falls from 2.17× at the smallest configuration to 1.21× at the largest.

## Limits and open problems they name

The no-unobserved-confounding assumption is inherited and is the paper's main stated limitation — the framework fits a Markovian model and says so, and the authors warn that clocks can still be confounded even where the marginal estimate is right. Every effect number comes from a simulator built with the same generative family the model assumes, and the real-data evaluation is predictive AUROC, not causal recovery: they say explicitly that validation on real effect-estimation questions is still needed. Ties demand an ordering chosen by the analyst; they show it is nearly free on this simulator but the choice is not learned. The prior method they compare against is described by them as hard to tune, and the direct predictor wins one task outright.

## What we take from it

Three things. **First, a measure:** score an intervention by the *change* in error across the shift, not by absolute error, and keep both columns — the re-timing ablation's in-distribution error was already higher, so only the paired before/after reveals that the failure is specifically a failure to honour the intervention. **Second, a warning that bears directly on our own probing:** the paper's opening argument is that factorising time-given-type makes a timing intervention leave the type distribution untouched — the perturbation touches a margin nobody is measuring. Any interventional probe we design on a sequence model faces the same trap, and the antidote is to say which conditional the edit sits in and then report the distribution that the edit should not have moved but did. **Third, a framing:** an explicit, falsifiable world model buys the ability to price many policies from one trained artefact, which is the economic argument for building a white-box model rather than a bank of task-specific probes.

## Tags

unit: whole-model
form: replacement-model
method: other
eval: prediction/simulation
goal: understanding
