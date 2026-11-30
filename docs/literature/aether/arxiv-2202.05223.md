# Reliabuild: Searching for High-Fidelity Builds Using Active Learning

- **Key:** arxiv-2202.05223
- **Authors / organisation:** Harshitha Menon, Konstantinos Parasyris, Tom Scogland, Todd Gamblin; Lawrence Livermore National Laboratory
- **Date:** 2022-02 (v1 2022-02-10)
- **Link:** https://arxiv.org/abs/2202.05223
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
A modern scientific application pulls in hundreds of packages, and the version of every one of them is a free choice. Package maintainers therefore write version constraints by hand, and at the scale of an HPC software stack those hand-written ranges are not tested against every combination. The authors want a configuration that actually compiles, found without building everything, because the number of possible version vectors is combinatorial and a single build is slow. The larger goal is to let a package manager's solver stop relying on human-authored compatibility claims and start from measured compatibility. Their framing of the object is worth noting up front: a build is a boolean function over a vector of dependency versions, and it is expensive to evaluate.

## What they studied
61 packages from the Extreme-scale Scientific Software Stack (E4S), managed by Spack. The unit of analysis is a **configuration**: one version chosen for the root package and for each of its transitive dependencies (a concrete spec). Package counts per root range from 30 to 1000 configurations in the dataset, and dependency counts from 13 to 183. Two surrogate models are compared against uniform random selection.

## How they did it
They sampled concrete specs at random from Spack's concretisation space, sampling versions only (variants and compilers were held out of the sample), and built each one on a 3,018-node Intel Xeon cluster using a farmer-worker scheme: a control process walks the dependency DAG and hands ready nodes to workers running concurrent `spack install` instances; a failed node marks all its dependents failed recursively. Because Spack identifies builds by a Merkle hash of configuration metadata, shared dependencies were built once - the dataset's 31,186 root builds imply 83,796,782 installs naively and 56,645 unique package configurations by hash. Selection then runs as sequential model-based optimisation: seed with 20 uniformly random builds, fit a surrogate that scores every candidate cheaply, build only the argmax, add the outcome, refit, repeat. Two surrogates are compared. The **Bayesian** one models the joint density of version vectors separately for builds that succeeded and builds that failed, factorised as a product over the dependency graph's nodes and edges into terms of at most two variables (so a pair term exists for each parent-child edge), and ranks candidates by expected improvement derived from the ratio of the bad to the good density. The **wisdom-of-the-crowd** one treats each package's version probability as its frequency among observed successful builds, independently across packages. Pairwise importance is read off the JS divergence between the good and bad densities for every node and edge in the graph.

## What counts as an explanation here
Two things, and they are different in kind. First a **surrogate model**: a cheap probabilistic replacement for the build function, phrased as a factorisation over the package dependency graph and explicitly justified by a physical claim - a package fails when its parent-child edge cannot build. It is deliberately partial: binary outcome, no failure message, no compiler, no variant. Second a **pairwise importance ranking** - a scalar per node or edge, from JS divergence between the good and bad distributions - and a per-version-pair heatmap from the expected-improvement ratio, presented as candidate dependency constraints a solver could adopt. Neither is a causal claim about *why* a pair fails.

## How they judged success
Precision (fraction of selected configurations that built), recall (fraction of all buildable configurations in the dataset found within the selected samples), and area under the precision-recall curve. Random uniform selection is the sole baseline. Each configuration is scored ten independent times and the mean is reported. For the AUPRC comparison they split the dataset in half, run 100 selection steps on the training half, and score on the held-out half.

## What they found
Both surrogates beat random selection on precision and recall across most packages; the Bayesian model holds a higher AUPRC than wisdom-of-the-crowd, and the gap widens at larger recall cutoffs, so the Bayesian model is better at finding *all* the good builds rather than a few early ones. The headline claims are comparative and package-conditional: on several roots (Abyss, Bolt, libnrm, OpenMPI) the method selects roughly three times as many buildable configurations as random selection, and for others (Chai, OpenMPI, py-petsc4py, slepc) it finds all high-fidelity builds in about half the samples random needs. All three methods coincide at the 20-sample bootstrap, as they must. The largest importance scores are dominated by build-tooling edges - autoconf, m4, perl, libtool, numactl, cmake pairs - rather than by the numerically interesting libraries, and the per-pair heatmaps for Abyss, ADIOS and OpenMPI expose specific version blocks that do not co-build.

## Limits and open problems they name
None stated. The paper has no limitations or threats-to-validity section that I could find; the closest thing is S2.1.2's admission that the sampled space excludes variants and compilers. What is absent without being named: the dataset is a random sample of the version space, so recall is recall *within the sample*, not within the true space; no seed, interval or significance test is reported on any cell beyond the ten-repeat mean; the two surrogates are not matched in the number of free parameters, so "Bayesian is better" is a comparison of two designs as shipped rather than of two estimators at equal capacity; and nothing measures whether the constraints the model proposes, if adopted, would prevent failing builds in a fresh sample.

## What we take from it
A **method** worth copying almost verbatim for our own probing: iterative surrogate-driven selection with a random seed set, where the surrogate is a factorised density over a graph we already know how to draw. The pair of densities scored by divergence is a clean, cheap importance measure, and it separates "this component matters" from "this pair matters" - a distinction our attribution work has mostly collapsed. A **warning** comes free with the design: the importance score is a difference between two fitted distributions on the same scarce sample, so it inherits the dataset's class imbalance in a way the paper never plots beside the ranking; the packages with the most buildable configurations (pumi, hdf5) have near-baseline precision and contribute nothing, and the ranking's top entries are build tooling rather than the libraries the paper's motivation names. Practically, the entry's value to us is as a template for **expensive-evaluation acquisition over a structured discrete space** - the same shape as choosing which input to probe next when each probe costs a forward pass.

## Tags
unit: whole-model
form: replacement-model
method: other
eval: prediction/simulation
goal: science
