# DocGallery: Diagnosing Multi-Hop Visual Reasoning in Rich Documents

- **Key:** arxiv-2612.01118
- **Authors / organisation:** Zhiheng Li, Zongyi Li, Hengrui Zhang, Ziyu Su, Jun Lan, Beibei Zhang, Yansi Li, Linhan Cao, Zhiyin Yu, Jiaxian Chen, Jianing Zhang, Haobo Lin, Hao Yu, Kang Liu, Linnan Zhao, Huijia Zhu, Weiqiang Wang, Zongyang Ma, Ziqi Zhang, Chunfeng Yuan, Bing Li, Weiming Hu; School of Artificial Intelligence UCAS, Ant Group, CAS Institute of Automation, and several collaborating universities
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01118
- **Kind:** benchmark
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Scores on the standard document and chart suites have crowded into a narrow band, so a leaderboard built on them can no longer say which vision-language system is better or where any of them still breaks. The authors argue the crowding is an artefact of the images: a page carrying one chart or figure asks a single act of reading, whereas the documents real agents are handed — drawings, forms, maps, dense reports — make one answer depend on several places at once, with the result of one reading deciding what must be read next. Their goal is a benchmark that is hard enough to separate the leaders without having been assembled from their failures, whose reference answers stay exact however long the chain gets, and which records enough per-question structure to say *which property of a question* causes a model to fail. That last aim — attributing score to a measured property of the item rather than to item-level anecdotes — is the general form of what our program has been circling for twenty-odd runs.

## What they studied

Eighteen frontier multimodal models, mostly with published parameter counts but several with none, all run in thinking mode with a shared output cap. The unit of analysis is a **question over a single very large synthetic page**, carrying a dependency graph whose steps the paper calls hops; the page comes from one of 120 documents rendered from source code across ten domains, at a mean of seven and a half thousand by six thousand pixels. There is nothing about network internals here: the objects are pages, questions, hop graphs, evidence boxes and final JSON answers.

## How they did it

Construction replaces annotation with generation. A fact ledger fixes the entities, values, rules and spatial relations a page must display; a coding agent writes the layout in markup and styling, checks its own boxes for overlap, and hand-writes dedicated code for the awkward parts — a handwriting sample drawn character by character from an isolated-character corpus, a map, instrument panels, a three-dimensional station model; then the source is rendered. Questions are built over the same ledger: a question is planned, split into reading sub-questions that pull facts off the page and reasoning sub-questions that consume earlier answers, composed into a hop chain that records dependencies and evidence boxes, and validated. Validation is the load-bearing part — each hop has to change the outcome, any shortcut that would let one be skipped has to fail, and two solution programs written separately by different methods must reach the same exact answer; a failure sends the question back to the step that caused it. Quality is then checked at three levels: source (the two programs agree), image (each page is inspected whole and then region by region at full resolution for legibility), and human (three graduate students solve a tenth of the questions in every hop range from the image alone, an expert grades them and reviews the references). Evaluation sends each page at a resolution at which its small text was confirmed legible, tiled with an overview when it exceeds a model's single-image limit, and scores strict JSON output with a deterministic program — no model judge, and a correct value in the wrong serialisation is counted as an error. A separate tool arm runs each model inside a coding agent that may crop, rescale and view regions, capped at twenty-four successful tool calls.

## What counts as an explanation here

The explanation takes the form of a **dataset plus a diagnosis by property**: an accuracy number for each model, attributed to the number of hops its reference solution requires, to the length of its response, to whether it had tools, and finally to an LLM-assigned error type (misread, miscombined, invented, or terminated). What the authors fit is a *model of the model* — a per-hop survival probability that predicts accuracy at any chain length from one number. It is partial and behavioural: it says nothing about how a page is encoded, and its most predictive quantity is a scalar fitted to four aggregate points.

## How they judged success

Accuracy under exact-match program scoring, split by hop range; a Spearman correlation between accuracy and mean output tokens; a share-of-questions-capped statistic with an explicit "capped counts as wrong" rule; a rerun at twice the cap to separate budget exhaustion from inability; a human-solver reference at three familiarity levels, both blind and with evidence boxes marked; comparison against published MMMU-Pro and CharXiv reasoning scores on the same model roster, reported as the spread of scores across models; a per-category spread check (ranking correlation within each domain); and a two-parameter fit of accuracy against chain length with reported coefficients of determination. Every table is printed for all eighteen models rather than for a shortlist.

## What they found

Accuracy runs from about forty to about eighty-nine per cent, with two models above eighty-five and eight below half; the leader still misses about one question in nine. Long chains are where the field opens up: between the shortest and the longest hop range the drop spans nine to forty-two points, no model exceeds eighty-one per cent on the longest range, and the ordering of the top models changes with chain length — the model that leads on short questions is third on long ones. The fitted per-hop success rate explains most of the between-model variance, ranges from about zero point eight eight five to zero point nine eight nine, and a tenth of a point per hop compounds into a two-thirds gap over ten hops. Response length is *negatively* rank-correlated with accuracy at about minus zero point eight three, and for the three shortest-answer models the cap accounts for the large majority of their errors; rerunning their capped questions at double the cap moves the worst of them up by roughly twenty-one points but still leaves them tens of points behind the leader. Tools split the roster: on all questions they remove between eighteen and twenty-four per cent of the errors of the three strongest models run exhaustively, while on a uniform subset eight of the eighteen lose points, mostly because tool rounds eat the output budget or the answer stops being canonical JSON. On error type over roughly five thousand attributed responses, failures of combination dominate at nearly two thirds, misreads are a near-constant minority across models, invention is concentrated in two models, and failures to terminate cluster in three. On human comparison, two models exceed the most familiar solver's accuracy while ten sit below the least familiar one's, and marking the evidence boxes lifts human accuracy by eight to fifteen points. Across models the domain ranking is stable but content difficulty is not: history and transport are hardest, research publications easiest.

## Limits and open problems they name

Generated pages span a bounded range of layouts and tasks, so the conclusions need external validation on real documents, and only a tenth of the sample had its visual support checked by a human. The shared output cap depresses the scores of verbose models by twelve to twenty-one points for three of them, so the headline table mixes ability with budget. Tool runs use two different agent environments with different instructions and tools, and tiling differs by API. The error-type attribution was done mainly with two language models, which makes the type shares dependent on those classifiers; and queries the paper does not raise that a reader should — one page-first chain per question means the chains never split or merge, the fit is four aggregate points with chains per hop assumed independent, and a quarter of questions are neither Chinese- nor English-primary content in mixed language.

## What we take from it

Three reusable things. **A way to get exact ground truth without annotating it**: generate the artefact from a source that already records the facts, then compute answers from that source and verify that the rendered artefact supports them separately; the source becomes the truth and the render becomes the thing under test. **A difficulty lever that is not the model's own failure list** — depth of the required chain — set in the source, which means the item set is fixed before any model is run and cannot be tuned to the current leaders. And **the single-parameter accuracy model**: when a task is a sequence of dependent steps, one fitted survival rate predicts accuracy at every length, and the difference between two models becomes a *per-step* number rather than a leaderboard gap — which is exactly the shape a predictive white-box account of our own probes would want: a per-step probability whose composition predicts a downstream score, checked against the observed curve and reported with its fit quality.

## Tags

unit: whole-model
form: description
method: other
eval: benchmark
goal: evaluation-of-methods
