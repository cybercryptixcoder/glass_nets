# Decodable, Not Transferable: Latent Actions Across Worlds

- **Key:** arxiv-2612.06101
- **Authors / organisation:** Alessio Colombo, May Lee, Elyanne Oey, Isabelle A. Kampono, Stipe Frkovic, Dheeraj Varghese, Cees G. M. Snoek; University of Amsterdam
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.06101
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Latent action models learn a compact code for the change between two frames and are then read as if that code were an action primitive — the idea being that a "move left" latent means the same thing whatever the level, sprite or game. The authors want to check that assumption instead of assuming it: they ask whether the action signal is present in the code at all, whether it can be read out inside an environment the reader was fitted on, and whether the same reader carries over to an environment it never saw. The larger motivation is that a world model trained on unlabelled video is only useful as a reusable action interface if the mapping from code to action is stable across the visual context it was trained on.

## What they studied

Three pretrained visual encoders used as latent action models: AdaWorld and Olaf-World (both continuous, 32-dimensional transition latents, roughly half a billion parameters each, 16 encoder and 16 decoder blocks, VAE bottlenecks, one adding a sequence-level alignment to a frozen V-JEPA 2 teacher), plus VideoFlexTok, a general video tokenizer with no inverse-dynamics objective at all, probed at a 192-dimensional token prefix or the full 1,536. The unit of analysis is a probe fitted on the latent of a frame pair, and the quantity behind it is the controller label (a button or key), not the network's internal units. Two corpora: a hand-curated collection of 193 retro platformers with four controller labels (left, right, crouch, jump), and 291 sessions over 15 games from Open Pixels2Play with 10 keyboard labels and simultaneous keys allowed.

## How they did it

For the first question they fit linear and shallow MLP probes on latents pooled over all games and score them against probes fitted on null pairs — both frames identical, so the input carries no transition. That control is the design's spine: it separates "the latent contains this label" from "the latent contains something about the transition". Alongside accuracy they compute the Fisher discriminant of the best single coordinate, the spread of class centroids against the spread of typical same-game samples, and the number of principal components needed for almost all the variance; then they retrain sparse autoencoders over a top-k sweep and repeat the probing on the sparse code, with game identity as an explicit positive control for whether the reparameterisation is working at all.

For the second question they fit one pooled probe per encoder and also one probe per environment, so that the pooled number can be compared with a fit that cannot use game identity. For the third, they hold out 39 of the 193 games entirely, fit one probe on 80% of the remaining 154 games' samples, and score the same weights twice — on the withheld 20% of the training games and on every sample of the unseen games. Because the retro classes are unbalanced they report against each test set's own majority baseline. Two controls follow: a fixed frame-spacing rerun (the default spacing differs by action, which is a cue in itself), and a truncation-only width control for the tokenizer comparison.

## What counts as an explanation here

Not a model of either encoder — an evaluation protocol and a refusal. What the paper produces is a decomposition of the claim "the latent action is an action" into three nested tests, a negative answer at the third, and a measured account of why the first two look better than they are (the code is mostly a description of the scene with a thin transition-dependent residual on top). There is nothing here that predicts a network's output from its state; the probes predict labels from a latent, and the paper's own verdict is that this predicts the environment as much as the action.

## How they judged success

Action accuracy against a majority-class baseline, exact-match accuracy, Hamming loss and per-key F1 for the multi-label corpus; the null-transition probe as the floor; the Fisher discriminant ratio of a single latent coordinate as an axis-alignment statistic; the ratio of the mean distance between samples that share an action but differ in game to the mean distance between samples that share a game but differ in action, as a scale-free entanglement measure; the within-versus-cross gap for one identical set of weights; and sparse-autoencoder explained variance, dead-feature counts and the linear-to-MLP gap as the test of whether a sparse basis recovers an action direction the raw basis hides. The comparison is per-game and per-key, never only pooled.

## What they found

The signal is there but weak and not aligned. Every encoder's real latent predicts actions well above majority while the null-transition probe sits at baseline for the same encoder at every depth, so the label is being read from the transition; but no single coordinate comes near the threshold of one where between- and within-class variance would be comparable, and the best single-coordinate scores are well under that threshold for all three. Few directions carry almost all the variance, and repeating the measurement on null pairs shows most of that structure surviving with no action taken — the latents read as scene descriptors.

The class means sit closer together than two ordinary samples that differ only in the action taken, which is the paper's clearest geometric statement of entanglement.

Inside an environment, deeper probes decode well. The nonlinear probes add tens of points over the linear ones, and probes fitted per game with no access to game identity still land far above baseline, though the per-game range runs from the game's own baseline to perfect. Depth helps every key on the multi-label corpus, including keys the linear probe could not read at all — the authors read that as a limit of the probe rather than absence from the latent.

Across environments the depth advantage reverses sign. One probe, one set of weights, scored on seen and unseen games: every encoder loses points, and the nonlinear probe loses an order of magnitude more than the linear one — it gains tens of points within the fitted environments and lands near the linear probe's level, or below its own, on the unseen ones. In absolute terms the drop is larger for the stronger latent action model than for the weaker one, so better within-environment decoding does not buy better transfer. The linear probe is the more honest estimate of what a new environment will support.

The entanglement measure points the same way on the retro corpus — game identity dominates the coordinates far more than the action label does, for all three encoders — and sits at parity or just under on the other corpus, which the authors attribute to an action there producing a broadly similar pixel signature in every game.

Sparse reparameterisation recovers game directions and does not recover actions. The autoencoder closes the linear-to-MLP gap for game identity and pushes game Fisher far above its raw reference on every encoder, while action Fisher stays near zero across the whole sparsity sweep and linear action accuracy on the sparse code tracks the raw latent to within a fraction of a point. Where the reparameterisation fails on the multi-label corpus, the failure is explained by one of the classes being "no key held", which lets a single feature lift every statistic at once — the authors decline to draw a conclusion there.

The tokenizer has no action objective and reads retro actions better than either latent action model at every probe depth, and its game identity is essentially perfect. The authors list four confounded differences at once (objective, width, input window, corpus) and report it as an observation rather than an architectural result; a width-only truncation control narrows but does not close the gap.

## Limits and open problems they name

Two closely related latent action models, so the conclusions are scoped to them; whether the pattern holds in robotics is untested. Within retro games a label need not correspond to the same in-game behaviour every time, so each class contains heterogeneous visual effects by construction. The controller holds one action for four frames after sixteen idle frames, which makes action and visual consequence strongly correlated — the null-pair control removes the transition but does not separate the action from what it visually does, and controls that perturb action-correlated cues are named as future work. Frame spacing differs by class in the default construction, and although the fixed-spacing rerun keeps the transfer failure, that rerun changes which pairs exist rather than merely how they are labelled. The tokenizer comparison confounds several factors. The sparse-basis finding rests on configurations that the authors checked only through the game-label positive control.

## What we take from it

A warning and one reusable statistic. The warning is the folder's own claim-ledger failure, in vision: a probe that reads a label from a latent at high accuracy inside the environment it was fitted on says nothing about whether the code carries an environment-invariant concept of that label, and the specific way it fails here — more probe capacity looks like more information right up until the environment changes — is a shape we should expect to recur whenever we fit a read-out on a narrow corpus and then call it a representation. The reusable statistic is the ratio of the mean distance between two codes for one concept seen in different contexts to the mean distance between two codes for different concepts inside one context: it is scale-free, needs no labels beyond the two brackets, and here it separates a representation that is conceptually organised from one that is contextually organised with a single number. The null-pair control — feed the network pairs that carry no transition and confirm the probe collapses to baseline — is the cheapest available check that the label is coming from the change rather than from the frame. And the observation that the general tokenizer beat both specialised models while being the most entangled is a useful caution about reading model design off a decoding score.

## Tags

unit: feature
form: probe
method: probing | SAE | other
eval: prediction/simulation | benchmark
goal: evaluation-of-methods | understanding
