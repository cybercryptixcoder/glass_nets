# Preserving Regularity in Finite-Precision Transformer Approximation

- **Key:** arxiv-2612.04218
- **Authors / organisation:** Yuling Jiao, Huazhen Lin, Yuchen Luo, Wei Shao, Jerry Zhijian Yang (Wuhan University; Southwestern University of Finance and Economics and New Cornerstone Science Laboratory; Huawei Technologies)
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04218
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 1 (background)

## What they wanted, and why
Approximation results for transformers usually count parameters as if weights were arbitrary real numbers, while deployed models store them in a fixed number of bits. The authors ask whether a standard transformer can at the same time approximate its target to a stated error, keep parameter storage under control, and preserve a prescribed smoothness bound on its output. The stakes they name are alignment with low-bit deployment, and the observation that quantisation can make a network more sensitive to small input changes even when its approximation error stays small. The goal is a constructive guarantee with explicit storage accounting, not an empirical study.

## What they studied
A single-attention-layer, single-head transformer acting on a matrix-valued input of shape (token dimension x sequence length), approximating matrix-valued targets whose components lie in a Holder class with a common modulus of regularity. The unit of analysis is the weight matrix and its stored bit-width: which parameter families are fixed constants, which carry the target, and in what fixed-point format each is held. No trained network is examined.

## How they did it
They build on a known piecewise-affine interpolant on a uniform grid and its Kuhn triangulation, refine that to a vector-valued feedforward network, and then realise the network exactly inside one attention layer. Embedding appends a one-hot positional code, a diagonalising feedforward block places each input entry in its flattened position, uniform attention averages the columns, and a final feedforward block evaluates the interpolant identically for every token and then uses the carried positional code as a gate so each token receives only its own output components. All of that structure, plus the scaling and gating constants, is target-independent and takes values in small discrete sets, so only the output coefficient matrix has to be quantised. They then analyse what truncation does to the perturbed interpolant: coefficient errors bounded by a small quantity can steepen local slopes, because neighbouring grid vertices are one grid spacing apart, so the regularity penalty grows with the grid resolution. Their fix is to scale the coefficients down before rounding, which opens a margin the perturbation is shown to fit inside, at the price of a uniform bias they keep at the interpolation error level. Finally they treat empirical risk minimisation over the resulting finite class of quantised transformers and bound its prediction risk.

## What counts as an explanation here
A constructive approximation certificate. It is a theorem-level statement about existence and cost: for every target in the class and every accuracy there is an explicit finite-precision transformer with a bounded nonzero-parameter count, a common bit-width bound, uniformly bounded error, and a preserved regularity bound. It does not predict the behaviour of any particular trained model, and it says nothing about which units do what.

## How they judged success
Asymptotic orders in the requested accuracy for the number of nonzero parameters, the common bit-width and the total stored-value bits, compared against a metric-entropy lower bound for the same function class; the preserved seminorm bound and modulus inequality as the regularity criterion; and, for learning, an expected squared-risk rate compared with the classical minimax exponent for Holder-smooth regression under sub-Gaussian noise. No experiments, no baselines, no datasets: the success criterion is that the constructive upper bound matches the lower bound up to a logarithmic factor while retaining the regularity guarantee.

## What they found
Under a fixed grid resolution chosen from the target regularity and accuracy, the stored nonzero parameter count scales as a power of the inverse error that depends on the flattened input dimension divided by the regularity exponent, the common bit-width grows only logarithmically in the inverse error, and total storage is the product, matching the worst-case lower bound up to that one logarithmic factor. Direct truncation of the coefficients leaves only a relaxed regularity bound, so the authors add pre-quantisation contraction with roughly twice the fractional bits and recover the exact prescribed bound while keeping the same asymptotic storage orders. Empirical risk minimisation over the quantised class reaches the classical Holder minimax exponent up to a logarithmic factor, and the same rate holds when the estimator is constrained to keep the regularity bound.

## Limits and open problems they name
Everything is proved for exact forward evaluation with weights stored at finite precision, so activation quantisation and arithmetic round-off are outside the guarantee. The construction uses uniform attention in a single layer and one head; guarantees for content-adaptive attention are listed as open, as are tractable estimators for the constrained class that would attain the stated risk rate in practice. Only worst-case asymptotics are bounded, with no constants tracked, and the relaxation between the norm used in the regularity bound and the Euclidean one costs a factor that grows with the input dimension.

## What we take from it
A warning and a framing. When we claim that a description of a network is faithful to the model we actually hold, we should say which parameter families are structural constants and which carry the fitted content, because that split is what makes a storage or precision edit expressible at all - here it is also what keeps quantisation error out of the hidden layers. The second takeaway is the pre-contraction trick as a general pattern: a discretisation edit that disturbs a sensitive property can be paid for by deliberately moving the solution away from the boundary of the allowed property, and the price should be reported as a bias against the error budget rather than hidden. Nothing here is a measurement, so it informs how we write guarantees rather than how we run them.

## Tags
unit: weights
form: replacement-model
method: weight-analysis
eval: prediction/simulation
goal: evaluation-of-methods
