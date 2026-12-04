# Structure Preserving Neural Networks for Nambu-Poisson Dynamics

- **Key:** arxiv-2612.03527
- **Authors / organisation:** Jay Dhesi (DAMTP and DPMMS, University of Cambridge); Takaharu Yaguchi (Institute of Mathematics for Industry, Kyushu University, and RIKEN Center for Advanced Intelligence Project); Carola-Bibiane Schönlieb (DAMTP, University of Cambridge)
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03527
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Learned dynamical models fit velocities well but are under no obligation to keep the geometry that real physical flows obey, so rollouts slide off the surfaces the true motion lives on. A family of architectures answers this by writing the geometry into the model class instead of penalising its violation: Hamiltonian networks learn a scalar energy, Poisson networks learn a skew bracket plus one energy. Nambu mechanics generalises the bracket from two arguments to n arguments driven by n−1 conserved functions at once, which is the natural language for systems with several independent first integrals. The authors want the same trick at that higher order: learn the n-ary bracket and the collection of invariants, so conservation of everything holds by construction rather than by training pressure. The larger goal is long-horizon fidelity — prediction that stays on the invariant set because it cannot do otherwise.

## What they studied

Three analytic ODEs with known structure, in low dimension: the free rigid body in body angular-momentum coordinates (three-dimensional, dynamics confined to a sphere), the Landau problem of a charged particle in a uniform magnetic field (four-dimensional, contractible state space, three independent invariants), and two coupled angular momenta (six-dimensional, a product of two spheres, five independent invariants). Baselines are an unconstrained neural ODE and a Poisson-structured coordinate-transform model of the same family. The objects learned are the state-velocity map itself — a coordinate change plus a set of scalar invariant functions — and not the weights of any language or vision network.

## How they did it

They rely on a classical local normal-form theorem: wherever the n-ary tensor is non-zero, there is a coordinate system in which it becomes the standard volume element, so the bracket collapses to a Jacobian determinant of n functions. Rather than parameterising a constrained tensor and fighting the identities it must satisfy, they parameterise the coordinate change that produces this normal form — an invertible network built from affine coupling blocks, hence explicitly invertible — and n−1 scalar functions on the transformed coordinates, one per invariant. The predicted velocity in the canonical frame is the cross product of the invariant gradients taken n−1 at a time (the top-dimensional case), and it is pulled back to physical coordinates through the inverse Jacobian of the coordinate map. Training is plain supervised velocity matching with a single squared-error loss over sampled state-velocity pairs; there is no antisymmetry term, no identity penalty and no conservation regulariser, because antisymmetry of the determinant form makes every learned invariant annihilate itself. They sample 5,000 analytic pairs uniformly per system with an 80/20 split, train each model ten times from independent initialisations, and report held-out velocity error as mean and spread over the ten runs alongside drift of each invariant averaged over twenty random initial conditions on the best run. Drift is measured as the time-mean relative departure from the initial value along fourth-order Runge-Kutta rollouts of fixed length.

## What counts as an explanation here

A replacement generator: a small, structured dynamical system — a coordinate map and a handful of scalar fields — that reproduces the observed velocities and, by construction, keeps a named set of quantities fixed. It is meant to be exact about the invariants it claims and approximate about the velocity field, and it does predict: the whole point is that rollouts from this object stay where the analytic system stays. The structure is a partial account of the system (which invariants exist and how many), not a complete characterisation of the manifold's global topology.

## How they judged success

Two measures, reported together: held-out vector-field mean squared error, and the time-mean relative drift of each invariant along rollouts. Comparisons are against an unconstrained neural ODE and against the Poisson-structured baseline given the maximum even rank its state space admits. Ten training seeds for the error column, twenty random initial conditions for the drift column. Rollouts are integrated numerically with a fixed-step classical scheme, and the longer horizons in the figures are used to make baseline drift visible. Table 1 additionally scores the model family against five named alternatives on six structural criteria — conservation by construction, multiple conserved quantities, non-canonical coordinates, bracket learned from data, higher-order bracket, compact leaf topology — as a yes/no grid.

## What they found

On the rigid body the structured model's velocity error is about three orders of magnitude below the Poisson baseline's (roughly 3.6e-06 against 8.4e-03) and its drift on both energy and the spherical invariant is under a third of a percent, against several percent for the baseline; the unconstrained network fits the field decently (about 3.9e-05) but drifts by a comparable few tenths of a percent on both. On the Landau problem the picture inverts on fit — the unconstrained and Poisson models both fit the field better than the structured model (about 1.3e-05 and 9.4e-06 against 2.6e-05) — and the structured model wins on drift, keeping all three invariants near or below one percent while the Poisson model's drift on the cyclotron-centre invariant reaches nearly nine percent with a spread larger than the mean. On the coupled spins the Poisson baseline is catastrophic, with drift on every invariant in the tens to hundreds of percent and spreads several times the means, the unconstrained network drifts a few percent on each, and the structured model holds four of five invariants under one percent and the fifth under five percent. Its velocity error there is the worst of the three (about 6.5e-04 against 7.9e-05 for the unconstrained model) — the cost is paid in fit, not in conservation. Structurally, the authors argue that promoting a Poisson system's invariant to a full invariant of a top-order bracket is what lets a single coordinate map cover a compact leaf on which no global canonical chart exists.

## Limits and open problems they name

The guarantees need the tensor to be nowhere vanishing; at singular regions the construction has nothing to stand on, and the authors say singular tensors are future work. Choosing the top-dimensional bracket commits the model to exactly N−1 functionally independent invariants, which suits maximally superintegrable systems and excludes rank-deficient structures — so the method's natural home is narrow. Cost per forward pass grows as N times the number of (N−1)-dimensional determinants, with an O(N) pullback on top, so high-dimensional state spaces are impractical. All data are analytic samples from three small systems with known closed-form structure; nothing is learned from a real trajectory with noise, partial observation, or an unknown number of invariants. The Poisson baseline is a re-implementation of a published approach rather than the published code, and is given the maximum even rank so that it learns a single energy, which is a choice in the comparison's favour and against it at once. Best-of-ten model selection is used for the drift column, so drift numbers describe a selected run, not the mean run; and no ablation isolates how much of the gain comes from the invertible coordinate map rather than from the extra invariants.

## What we take from it

A construction, and one warning. The construction: when a set of structural identities is awkward to impose as penalties, look for a normal-form theorem that turns them into a change of variables, then learn the change of variables — the identities then hold as algebra rather than as loss terms, and the claim "this quantity cannot move" becomes provable rather than empirical. This is the same move 1346 asked for in reverse (build the guarantee into the representation, then break the convention deliberately to test it) and it is the only entry in the folder where conservation is a consequence of the architecture's parameterisation and not of its optimisation.

The warning is sharper and is about how we read conservation numbers: here conservation by construction and accuracy of fit traded off against each other, and in two of three systems the most accurate velocity model was not the one that stayed on the manifold. A summary of a network that reproduces behaviour well is not thereby a summary whose invariants hold. Mechanical rule for us: whenever we publish a conservation, invariance or "did not move" number for an intervention, we report the behaviour-matching error from the same run, so a reader can see whether the invariant held because the model is right or because the model is structured to hold it.

## Tags

unit: whole-model
form: replacement-model
method: training-interpretable
eval: prediction/simulation
goal: science
