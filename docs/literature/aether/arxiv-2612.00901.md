# Lost After the First Sentence: How Fine-Tuning Stores Facts

- **Key:** arxiv-2612.00901
- **Authors / organisation:** Zhiyun Shi, ChiChih Hsieh, Yuxuan Chen, ChengXi Song, Qingzhi Zeng; Nanyang Technological University, Shenzhen University, and independent researchers
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.00901
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Fine-tuning a model on new documents is supposed to install knowledge it can then answer questions about without the document in context, and it keeps failing in two ways that the literature treats separately: the extraction curse (it can recite the text but not answer a rephrased question about it) and the reversal curse (it learns a fact in one direction and not the other). The authors suspect these are one failure with one cause, and they want to name the cause precisely enough that a training-time intervention follows from it. The larger goal is a theory of where a fine-tuned fact is actually stored — not in the weights as an isolated association, but at an address — because only an address-level account tells you which prompts will retrieve it. They then build and test a training recipe that removes the address.

## What they studied

Four instruction-tuned models: Qwen3-4B-Instruct-2507, Llama-3.2-3B-Instruct, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Data are the three knowledge-injection benchmarks released with the demasking fine-tuning paper: Wiki (94 documents, 3.8 sentences each), Biography (100 synthetic six-sentence biographies) and NameDescription (60 one-sentence documents), with forward questions (name to detail) and backward questions (detail to name) plus LLM paraphrases used where marked. The unit of analysis is unusually coarse and unusually apt for our purposes: **the sentence** — its position in the training document — rather than a neuron, feature or head.

## How they did it

First they diagnose. They group forward questions by which sentence of the training document holds the answer and measure accuracy separately for the first sentence and any later one. Then, because accuracy alone cannot say whether a later fact was lost or merely lacks a key, they run a generation-free ranking probe: each candidate value is scored by log-likelihood under the fine-tuned model after a single prefix cue — the start of the fact's own sentence, the sentences before it, the subject's full name substituted for the pronoun, another document's sentences — and they record how often the gold value ranks first among all values of that attribute across the 100 biographies. They also continue the training text from controlled prefixes, re-train with each document shuffled once into a fixed new order to see whether recall follows the fact to its new slot, and prime questions with the document's first sentence (and with another document's) to test whether entry happens through the opening.

Second they intervene. **Anywhere** keeps demasking's reconstruction objective and hyperparameters and changes only how training samples are assembled: every epoch each document's sentences are reshuffled (equivalently, every sentence is eligible to be first, last, or between new neighbours); in half the samples masking hides whole sentences rather than tokens, so predecessors are removed outright instead of partially masked; in 15 percent of samples only the subject's name is visible, tying each fact to the one cue a question supplies; and 20 of the base model's own GSM8K solutions are mixed in each epoch with loss applied only at sentence-start tokens. Controls vary the unit that moves (blocks of 2 and 4 adjacent sentences), fix the shuffle after one draw, replace whole-sentence masks with contiguous span masks, pin the opening sentence in place, and give demasking the same two additions.

## What counts as an explanation here

A storage account with an address: a fact is filed under the text that precedes it, so its retrievability is predicted from position rather than from content. It is a partial, mechanistic description of a training-time phenomenon, and it is predictive in a narrow, checkable sense — move a sentence and the prediction is that recall moves with it, which they test. There is no claim about which parameters hold the association; the sentence is the finest grain they operate on.

## How they judged success

LLM-judge accuracy (five labels — correct, partial, bind, invent, refuse — with only correct counting) under the official protocol (greedy, 128 new tokens) and a **brief protocol** (question suffixed "Answer briefly.", cut at 32 tokens) designed to strip credit for recitation; a recitation measure (share of answers containing at least two training sentences verbatim); generation-free ranking accuracy over 62 to 100 candidate values; paired two-sided sign tests over questions, with a document-level sign-flip permutation as a second read; Wilson intervals; two additional judges for regrading (one of them the original paper's judge, agreeing with theirs on 97.2 percent of 5,096 answers); general-ability retention on GSM8K, IFEval, MMLU and a 200-question retention probe; and token-swap diagnostics that substitute the base model's token at chosen positions to locate where an ability was lost.

## What they found

Under demasking, forward accuracy is 97.0 percent when the answer is in a Wiki document's first sentence and 53.0 percent when it is later; the same gap appears on all four models and both multi-sentence benchmarks, ranging from 3.1 to 44.0 points. The later facts are present — continuing the training text produces them 98 percent of the time — but the ranking probe shows they are keyed to their predecessors: the sentence immediately before a fact ranks it first, while the subject's name ranks it first only 2 to 68 percent of the time and the start of its own sentence barely above the base model. Training on documents shuffled once into a fixed new order moves recall with the fact: a later fact promoted to the front rises from 27 to 58 percent, a first-sentence fact demoted falls from 95 to 60 percent, and backward questions whose name-bearing sentence is moved later collapse from 62 to 25 percent while reshuffling every epoch holds them at 73 percent. Pinning the opening sentence while shuffling the rest drops backward accuracy to 44.7 against 69.3 without the pin. Placing the first sentence before a question lifts brief accuracy on later-fact questions from 34 to 58 percent while another document's first sentence gives 27 percent, and 73 to 87 percent of demasking's forward biography answers begin by reciting the opening sentence.

Anywhere averages 85.0 against demasking's 74.1 across sixteen directions on four models, leading in fifteen and significantly in fourteen; the two are level on first-sentence facts and Anywhere is ahead on later facts in all eight settings. Under brief answers the separation widens (Qwen3-4B Biography forward 50.2 against 25.5) and the generation-free ranking probe with the subject's name as cue puts the gold value first 96 and 94 percent of the time against 25 and 32 percent for demasking. Shuffling units of 2 or 4 sentences recovers almost nothing (67 and 71 percent forward against 83 for single sentences) because an internal sentence keeps its predecessor. General ability is lost at sentence starts specifically: substituting the base model's token at sentence starts, about 7 percent of tokens, restores GSM8K from 41.5 to 81.8 on Qwen3-4B while the same share swapped at random positions gives 44.0, the pull toward biography pronouns concentrates in layers 12 to 18, and sentence-start replay closes the gap on every model.

## Limits and open problems they name

The diagnosis is offered for this fine-tuning regime on these benchmarks; the authors do not claim the positional filing is how pretraining or large corpora work. Sentence splitting is mechanical, so a fact that spans sentences has no clean address. The claimed generality across architectures is four models chosen for size, two families. The anchor rule (capitalised words opening the document) assumes the subject is named there. Their own reproduction of the reported demasking numbers is lower on several cells, which they investigate at length rather than explain away, and conclude the published figures sit on a rising curve not reached at the stated budget. The paper names no mechanism inside the network — no head, layer or feature is identified as the thing that implements positional filing.

## What we take from it

Three things. **A cue-substitution probe design we can copy:** hold the fact fixed, swap only the retrieval cue, and read retrieval from a likelihood rank without generating anything — this is how we should test a probe or a feature's claim to encode a fact, because "the model can answer with the document present" and "the model can retrieve from the cue a question supplies" are different claims and the probe separates them cleanly. **A measure that deletes a shortcut:** their brief protocol exists because the free-form protocol credits recitation whenever the gold string appears somewhere in 128 tokens, which inflates every method that memorised order; any readout we build through generation should be scored on an output short enough that the shortcut cannot fire. **A warning about what a behavioural readout localises:** the strongest claim in the paper is an effect of *relabeling inputs at training time*, and it is invisible if you only measure end accuracy — you need the position-stratified view and the rank probe to see it. The contrast with ablations is worth keeping: here an intervention on the data re-addresses the knowledge without touching a weight, so a white-box model that only explains weight-determined behaviour cannot represent this failure at all.

## Tags

unit: whole-model
form: description
method: training-interpretable
eval: downstream-task | benchmark | ablation
goal: understanding
