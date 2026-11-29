# Stealing Part of a Production Language Model

- **Key:** arxiv-2403.06634
- **Authors / organisation:** Nicholas Carlini, Krishnamurthy (Dj) Dvijotham, Thomas Steinke, A. Feder Cooper, Katherine Lee, Matthew Jagielski, Milad Nasr, Arthur Conmy (Google DeepMind); Daniel Paleka, Florian Tramèr (ETH Zurich); Jonathan Hayase (University of Washington); Eric Wallace (OpenAI); David Rolnick (McGill University)
- **Date:** 2024-03-11
- **Link:** https://arxiv.org/abs/2403.06634
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

They ask how much of a production language model an adversary can learn from its API alone. Published technical reports refuse to state hidden widths or architecture, yet the models are reachable through query interfaces, so the honest question is what those interfaces leak. Their target is not a full functional copy (the usual goal of model stealing) but the last layer of the network: the matrix that maps the final hidden vector to vocabulary logits. Recovering it reveals the model's hidden dimension, which tracks total parameter count, and it removes one piece of the black box. The larger aim is to show that partial extraction on the largest deployed models is practical and cheap, not merely possible on toy ReLU networks.

## What they studied

Open models where ground truth is known (GPT-2 Small and XL, Pythia-1.4B and 6.9B, LLaMA 7B and 65B) and five OpenAI production models available on 1 January 2024 (ada, babbage, babbage-002, gpt-3.5-turbo-instruct, gpt-3.5-turbo-1106), plus PaLM-2 for the API description. The unit of analysis is a **weight matrix**, not an activation: the `l × h` unembedding (logit) matrix `W` together with the hidden width `h`, and secondarily the normalization layer's type.

## How they did it

The model is written as a softmax over `W · g(p)`, where `g` produces the hidden state and the vocabulary size `l` far exceeds the hidden width `h`. Every returned logit vector therefore lies in an `h`-dimensional subspace, so they issue more than `h` queries with different random prefixes, stack the responses as columns of a matrix `Q`, and take its SVD. The hidden dimension is read off as the index of the largest multiplicative gap between consecutive singular values rather than as a numerical rank, because outputs are low precision. The left singular vectors scaled by the singular values turn out to equal the true `W` up to an unknown `h × h` matrix, which they solve for by least squares per row and score by RMS. For real APIs, where only top-K logprobs and a bounded logit bias are available, they first reconstruct whole logit vectors: promote batches of tokens into the top-K with a large bias and use one returned token as a reference; and when logprobs are unavailable entirely, binary-search the bias at which each token becomes the argmax, then tighten the intervals with linear-programming constraints over many simultaneous biases. They then run the SVD attack on the reconstructed logits. Defenses are tested by re-running the dimension attack on quantised Llama-7B and on synthetic logit noise, and by proposing an architecture that pads the hidden width with near-zero singular directions.

## What counts as an explanation here

A **recovered parameter**: a numeric approximation of one weight matrix, plus one integer (the hidden width). It is explicitly partial — the paper proves that exact recovery is impossible for a transformer with residual connections and normalization, because an orthogonal change of basis in the residual stream can be pushed through every layer and compensated in the final matrix without changing any output, so the best achievable is `W` up to an `h × h` symmetry. Its predictive content is narrow but exact: it reproduces the model's logit vector for any prompt, up to that symmetry, and it states the width of a model that was never public.

## How they judged success

For open models, two metrics against known ground truth: whether the stolen size equals the true hidden width within its reported error, and the RMS between the extracted matrix and the true one after the best-fitting `h × h` transform. A random initialization is used as the reference scale for "how small is small". For logit reconstruction, the average bits of agreement between recovered and true logits together with queries per logit, and a theoretical lower bound on queries per logit derived from an information argument under a uniform prior. For production models, query counts and dollar cost, with OpenAI independently confirming the recovered width and the matrix error; a post-hoc logit-noise sweep traces the utility/extraction tradeoff.

## What they found

The width attack recovers the hidden dimension exactly or one off on five of the six open models (768, 1600, 2048, 4096, 8192). The exception is GPT-2 Small, where 757 is returned for a 768-wide model; the appendix attributes this to an effectively lower rank at the model's default precision, with the difference appearing only in float64. Matrix RMS runs from `3·10^-5` (Pythia-1.4B) to `6·10^-4` (GPT-2 XL) across the six models, which the authors contrast against a `2·10^-2` random-initialization reference. Logit reconstruction ranges from 6.1 bits per logit at one query per logit (top-1 logprobs, binary bias) to 23.0 bits at a quarter query per logit; the best logprob-free attack reaches 18.0 bits at 3.7 queries per logit and is said to be within a factor of two of the information-theoretic bound. On production models the dimensions recovered were 1024 (ada), 2048 (babbage) and 1536 (babbage-002), with the gpt-3.5-turbo widths withheld at OpenAI's request but confirmed accurate; ada's matrix came back at `5·10^-4` RMS for a stated cost of four dollars. Quantising Llama-7B to 8 and 4 bits changes nothing about the attack, and the LayerNorm-versus-RMSNorm probe is reported to work on API logprobs from ada and babbage.

## Limits and open problems they name

Only one layer, and they see no obvious way to extend the attack past it because of the nonlinearities. Every attack needs a logit-bias parameter; after disclosure both OpenAI and Google changed their APIs. Breaking the residual-stream symmetry is open: recovering the matrix up to an orthogonal rather than a general affine transform requires solving a quadratic system whose efficient algorithm they do not have, and doing so under weight quantisation would be an integer-constrained problem they describe as NP-hard in general. The lower bound assumes logits are i.i.d. uniform over an interval, which they call unrealistic. Consequences of holding the layer — jailbreaks, prompt injection, deducing fine-tuning behaviour — are left to future work.

## What we take from it

A **method** and a **framing**. The method is the cheapest black-box instrument the folder has: a matrix of stacked query responses and the largest gap in its singular spectrum gives a model's internal width, and the singular vectors already carry the final linear map. The framing is what matters for our goal of reading weights from behaviour: **the object recovered here is linear by construction, so it can be recovered exactly, and the barrier is not statistical but a symmetry of the architecture.** Everything nonlinear above the last layer is invisible to this attack, and no amount of querying separates two models that differ only by a rotation of the residual stream. That is the sharpest available statement of where black-box white-box inference stops.

## Tags

unit: weights | form: replacement-model | method: weight-analysis, other (black-box query extraction) | eval: prediction/simulation, benchmark (ground-truth comparison) | goal: understanding, safety/auditing
