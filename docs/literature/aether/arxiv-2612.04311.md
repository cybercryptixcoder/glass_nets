# Grab, Drop, Glue: Formalizing Deep Learning's Data Flows

- **Key:** arxiv-2612.04311
- **Authors / organisation:** Vincent Abbott; Gioele Zardini — Laboratory for Information and Decision Systems, Massachusetts Institute of Technology
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04311
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

A deep learning model is usually described as a mathematical function, and that description quietly loses most of what the model actually does with data. Parameters are inputs that the signature never mentions; random seeds make a subset of components stochastic rather than functional; activations are stored on the way through and read back on the way home in reverse order; values are reindexed and reused far from where they were first computed. The authors want a formal object that keeps all of this as first-class structure rather than as an implementation afterthought, so that architectures can be compared, rewritten and optimised as mathematics instead of as code. Their stated longer goal is a representation that can compress and analyse model architectures and support an algebraic account of optimisation tricks such as recomputation in attention. It is a foundations paper: the contribution is a definition and a set of worked instantiations, not a model or a measurement.

## What they studied

No trained model and no dataset. The object of study is the *data-flow structure of modules*: the taxonomy of things that move through a model and where they come from and go to. They enumerate the kinds they care about — loaded parameters, generated randomness, the forward activation flow, the reversed flow of backpropagation, and reverse-chain weight updates — and then instantiate the framework on four recurring patterns they say are awkward in a pure functional view: dropout seeds alongside a deterministic linear core; broadcasting over a batch axis where some quantities are replicated and others are not; long-range reuse of a stored value as in reindexed attention; gated sparsity as in a top-k mixture-of-experts gate; and the LIFO tape of a UNet.

## How they did it

They build the framework in layers, each layer adding exactly the structure the next one needs. The base is the symmetric monoidal category — sequential composition, parallel product, and rearrangements — with a hypergraph presentation in which an expression becomes a bag of morphisms joined by uniquely named nodes, which removes the arbitrary order in which the same expression could have been composed. On top of that they define a grab-drop category: for each object a *grab* with empty domain that yields a named value and a *drop* that consumes it, realised as extra domain and codomain nodes in the hypergraph, which is how a value stored at one place is retrieved at another. Then a heterogeneous taped category: an indexed family of these grab-drop categories, each with its own structure functor (possibly contravariant, i.e. running backwards) into a shared target category, packaged as a monoidal product with *cut* functors that isolate one chain and a *glue* map that reassembles them. Transfers between chains are only allowed when the two functors agree on the transferred object, so the assembled expression is well defined. For deep learning they plug in Borel stochastic maps for randomness and piecewise analytic functions for the activation core, with inclusion into the stochastic category as the unifying functor; broadcasting is imported from their own earlier treatment of array-lifted categories, distinguishing an inner lift (each copy independent, as for seeds) from an outer lift (one value replicated, as for weights). They then show backpropagation as a reverse-derivative chain and derive the storage-versus-recomputation equivalents by sliding morphisms across transfers. They report that the construction has been formalised by agents in Lean alongside the human-readable diagrams.

## What counts as an explanation here

A formal grammar: categories, functors, and equivalence classes of expressions, with a diagrammatic notation that a human can read off. An explanation of a module is an expression in this grammar plus its translation into a shared semantic category, and an optimisation is an equation between two congruent expressions — two programs that compute the same mathematical thing with different data movement. It is not complete in any predictive sense; it says nothing about what any particular network will output or which of its units matter. What it does claim to predict is *equivalence*: any two expressions related by the sliding rule are interchangeable, so a rewrite justified by the algebra is guaranteed not to change the underlying computation.

## How they judged success

There are no metrics, baselines or benchmarks, and the paper does not pretend otherwise. The evidence offered is that the definitions are well-formed (composition, product and rearrangement axioms are checked for each layer), that the framework can express the case studies without ad-hoc extensions, and that the derived congruences reproduce known tricks mechanically — the Flash Attention storage trade-off falls out of the sliding rule rather than being postulated. The Lean formalisation is cited as a machine-checkable complement to the prose, but no verification statistics or coverage are reported, so this entry treats it as an advertised artefact rather than an evaluated one.

## What they found

The main claim is expressivity with a small axiom set: assuming only composition, products and symmetries, the same algebra yields a deterministic theory and a Markov theory, so deterministic and stochastic components can be packaged into one module without a separate treatment of each. Congruence turns into an optimisation calculus — a calculation can be slid past a transfer, which is exactly a choice to recompute rather than to store, and the attention example is the recomputation of the score exponential from saved queries and keys instead of saving the scores matrix. They also give a small worked taxonomy of sparse axes: an associative *empty* unit standing in for the values a top-k gate did not select, so that elementwise and associative operations stay total, and a gallery of the resulting patterns (partial hypergraphs for long-range reuse, staged paired chains for UNets). Nothing is measured; everything claimed is a property of the definitions.

## Limits and open problems they name

Nothing is tested on a real model, on real hardware, or against a tensor compiler's actual optimisations; the cost claims are structural and no arithmetic is attached. The constructions are heavy — an expression's meaning lives across a family of chains with functors and transfers — and the paper relies on the reader accepting a chain of imported results (reverse-derivative categories, Borel stochastic maps, array lifting) rather than re-deriving them. The authors also concede that implementations carry details such as quantisation and floating-point non-idealities that the mathematical expression deliberately abstracts away, and are covered only by an auxiliary algebraic layer.

## What we take from it

A framing, and a method for bookkeeping rather than a result. The useful idea for us is that a model's **data flow is a claim about what is stored, what is recomputed, and what is shared** — parameter as input, seed as stochastic source, stored activation as a named value retrieved later — and that such a claim can be stated as an equation rather than as an implementation note. Concretely: when we write down what a probe layer or a circuit actually consumes, we can say whether two descriptions are equivalent or merely similar, and we can be explicit about which values are inputs (weights, seeds) and which are derived. It also supplies a language warning: an analysis that treats a model as a function of its input alone has already dropped the parameter and stochastic chains, and so cannot express interventions on weights as anything other than a change of function — which is precisely the distinction our white-box work needs to keep.

## Tags

unit: whole-model
form: description
method: decomposition | other
eval: none (no experiment reported)
goal: understanding
