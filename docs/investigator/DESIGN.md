# Glass Networks: the investigator design

*Dec 5, 2026. The target for the next version. It says what the system must be and why. How to build it is the
builder's choice, as long as every "must" below holds.*

## 1. What we are building, in one paragraph

An LLM that investigates a trained neural network the way a researcher would, and produces an interpretable model
of it that accounts for every weight. The LLM is free to probe the network any way it sees fit, writing its own code.
A toolkit of proven methods is available to it, but nothing forces it down a fixed path. Every claim it makes is
tested by an independent judge, written in code, that it cannot argue with. The investigation is organized as a set
of buckets: it starts with all the weights in one bucket and splits them, step by step, until each bucket is a part
of the network with a description that the judge has confirmed. At every moment, every weight is in some bucket.

## 2. Why: what went wrong before

- **The early lab** (`lab/constructor.py`, `lab/judge.py`) had the right core. An LLM probed the network by writing
  code, wrote a construction (an algorithm plus a map of where each step happens in the network), and revised it
  from the judge's reports. It verified two networks: a 32-weight RNN and a 226,000-weight transformer. But it
  explained the parts it found and said nothing about the rest, so nobody could tell how much of the network had
  been accounted for.
- **The box** (`box/`, Nov 26–28) replaced the LLM investigator with a fixed pipeline of hand-written methods. It
  is stricter and more honest (controls, a list of what is unresolved, a reader test), but it can only find what
  its methods were written to find. It works on the networks its methods fit and fails on the rest.
- **The drift** came from fixing each failure by adding a fixed step to the pipeline, instead of giving the
  investigator a new tool. Over time the LLM's role shrank to a final readability test. Evolving the box's own code
  (Helix, run `box_r1`) raised its score on training networks but lowered it on networks it had not seen.

The power of the original idea is the LLM's freedom: on a network nobody has seen, it can write the experiment that
network needs. This design keeps that freedom and adds what the box got right.

## 3. The parts

**The network.** Loaded in a Python environment where it can be run, read and modified: run on chosen inputs, any
layer's activations read, parts switched off, activations copied between inputs, weights edited. The early lab's
environment (`lab/kernel.py`) is the starting point.

**The investigator.** An LLM (DeepSeek V4.1 Flash by default) that works in that environment by writing and running
code. It decides what to try next. It must never be limited to a fixed sequence of steps.

**The toolkit.** Methods the investigator may call when they help, and ignore when they don't:
- the box's search tools: finding the directions a variable lives in, searching for a short formula that matches a
  variable;
- parameter decomposition (`lab/spd.py`), for splitting weights into pieces that do different jobs;
- anything else that proves useful.

The rule: **when the investigator gets stuck, add a tool, never a fixed step.** A tool is kept only if the
investigator solves networks with it that it could not solve without it.

**The judge.** Code, with no LLM in it, built on the box's checker (`box/verify.py`, `box/verify_vec.py`). It tests
every split and every description on inputs the investigator never saw, against controls (random directions,
weight-shuffled networks). The investigator sees the judge's reports, never its held-out inputs.

**The bucket map.** The output, and the investigator's working state. Section 4.

## 4. The bucket map

**A bucket** is a piece of the network's weights together with a description of what that piece does. The pieces of
all the buckets add up exactly to the network's weights. This is what "every weight is accounted for" means, and it
must hold at every step.

**It starts** with one bucket: all the weights, described as "computes the network's output". That description is
trivially true.

**A split** replaces one bucket with smaller ones, each with its own description, and states how they connect (which
bucket's output feeds which). A split is a claim, and the judge keeps it only if both hold:
- **each piece is simpler to describe than the bucket it came from;**
- **each piece acts on its own:** switching it off, or changing it, affects only what its description says it
  does, and the effect matches what the description predicts.

A split that fails is discarded, and its report goes back to the investigator.

**A bucket stops splitting** when it is one of these, each confirmed by the judge:
- **described:** a short description (a formula or an algorithm) that predicts what the piece computes;
- **a lookup:** the piece stores a table (for example, memorized training examples) rather than a rule. This is a
  legitimate answer;
- **irrelevant:** removing it changes nothing the network does;
- **unexplained:** nothing has worked yet. It stays on the map, with its size and the best attempt so far.

**Coverage** is the one number that says how far an investigation has got: replace every unexplained bucket with
something neutral (its average activity), and measure how much of the network's behaviour survives. Progress means
coverage goes up.

**Whole neurons or shares of weights.** One weight often serves several functions at once. If buckets can only hold
whole neurons or whole weights, a split can cut through the middle of two functions. So buckets hold shares of
weights (pieces that add up to the original), and splitting by whole neurons or layers is allowed as a first, rough
cut. This is the default; the builder may change it with evidence.

## 5. The loop

1. The investigator looks at the bucket map and the judge's latest reports, and picks a bucket to work on.
2. It probes that part of the network, with its own code or with tools, until it has a hypothesis for a split.
3. It proposes the split, with a description for each piece.
4. The judge tests the split and reports back.
5. Accepted splits change the map. Rejected ones are kept in the record, with their reports, so the investigator
   does not try them again.
6. Repeat until coverage stops rising or the budget is spent.

This is the evolutionary loop applied to the explanation: the investigator proposes changes, the judge scores them,
and only improvements are kept.

## 6. What it must produce

For each network:
- the bucket map, with every bucket's piece of the weights, its description and its status (described, lookup,
  irrelevant, unexplained);
- coverage;
- the judge's report for every accepted split;
- a one-page summary a person can read.

## 7. How we know it works

**First test.** Run it on networks the earlier systems could not finish:
- ARC's AlgZoo challenge network M16,10 (432 weights), where the early lab's account matched 97% of decisions but
  failed the judge's intervention tests;
- the box's held-out AlgZoo networks (second argmax M8,5, argmedian 8,5);
- the two networks the early lab verified, as a check that nothing was lost.

It succeeds if it reaches higher judge-confirmed coverage than both the early lab and the box on the networks they
failed, and still verifies the two they passed.

**Every later change** is judged the same way: does the investigator, with the change, solve networks it could not
solve before? Always check on networks that were not used to make the change.

## 8. Rules against drifting again

- The investigator is never replaced by a pipeline. If a step works reliably, it becomes a tool the investigator can
  call, not a stage it must pass through.
- The judge is never weakened to make a result pass. A change to the judge is a new, named version.
- This document stays the one-page truth about what the system is. If the system changes shape, this document
  changes first, with Shreyas's approval.
