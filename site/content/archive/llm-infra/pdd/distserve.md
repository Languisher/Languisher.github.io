---
url: /blog/llm-infra/pdd/distserve/
title: DistServe and the Case for Separating Prefill from Decode
content_lang: en
date: '2026-06-03T08:32:25.917Z'
author: Nan Lin
draft: false
tags:
- Prefill and Decode Disaggregation
- Paper Notes
categories:
- pd-disaggregation
- ai-infra
show_toc: true
aliases:
- /posts/distserve/
- /en/posts/distserve/
abbrlink: distserve
description: A chat user notices a long pause before the first word.
---

A chat user notices a long pause before the first word. Once the answer starts streaming, the gaps between words matter too. A summarization job may care more about when the full result is ready. These workloads put different demands on the same two phases of generation.

[DistServe, v3](https://arxiv.org/abs/2401.09670v3) asks how many requests per second each GPU can sustain while meeting a target fraction of time-to-first-token (TTFT) and time-per-output-token (TPOT) objectives. The paper calls this per-GPU goodput.

## Three problems with sharing workers

**Interference.** A prompt gives the GPU many input rows at once. A decode step typically adds one position per active sequence and must read the cached history. A long prompt can stall every stream waiting for its next token. Prioritizing those streams instead can push prompt waiting time past its deadline.

![Figure 1 compares the colocated workload with each phase in isolation](/media/posts/llm-infra/pdd/Attachments/distserve-figure1.png)

In the paper's 13B example, one A100 sustains about 1.6 requests/s with the phases together. The isolated capacities are 5.6 for prefill and 10 for decode under the illustrated objectives. Every request needs both phases. With two prefill GPUs and one decode GPU the ideal capacity is $\min(2\times5.6,10)=10$ requests/s, or about 3.3 per GPU, before transfer and queueing overhead.

**Scheduling trade-offs.** Running requests in arrival order is simple but leaves short jobs behind long ones. [Chunked prefill](/blog/llm-infra/chunked-prefill/) bounds how much prompt work enters a step. Smaller chunks protect streams at the cost of extra iterations and potentially poorer prompt efficiency. A mixed batch still has a shared step time.

**Coupled resource choices.** Intra-operator parallelism splits one operation, often using tensor parallelism and frequent collectives. Inter-operator parallelism splits layers into pipeline stages. Replicas add capacity for independent requests. With shared workers a single choice has to serve both latency targets.

## Sizing the prefill pool

![Prefill and decode respond differently to batch size](/media/posts/llm-infra/pdd/Attachments/ThroughputforPD.png)

In Figure 3(a), a 512-token input to the 13B model already approaches saturation on the tested A100. Profile the shortest saturating input length $L_m$ for the actual model and hardware. Combine shorter prompts toward that total. The batch token count is $\sum_i s_i$, which equals batch size times length only for equal lengths.

The two-A100 comparison for the 66B model illustrates how load changes the answer. At low arrival rates, splitting a single operation can reduce service time. At high rates, overlapping requests across stages can cut queueing time enough to win overall.

For intuition, an M/D/1 queue with Poisson rate $\lambda$ and deterministic service time $s$ has mean waiting time $\lambda s^2/[2(1-\lambda s)]$ when $\lambda s<1$. Near saturation a small change in capacity matters a great deal. Real prompts vary in length and a pipeline has several stages, so the formula is an illustration.

## Sizing the decode pool

Figure 3(b) shows the benefit of reusing weights across active sequences. Increasing the batch eventually runs into the TPOT bound or the memory needed for the histories. Figure 5 compares parallel layouts for the 13B model at batch size 128 and input length 256. Tight step deadlines can justify tensor parallelism. When the deadline already holds, compare additional stages or replicas for throughput.

## Paying for the handoff

The paper estimates about 1.13 GB of KV state for a 512-token OPT-66B prompt. At ten requests per second that is 11.3 GB/s, about 90 Gb/s of payload. A link at exactly that rate leaves no room for bursts or protocol overhead. Measure sustained bandwidth along the actual path and include any redistribution between different parallel layouts.

## How DistServe chooses a placement

Sections 4.1–4.2 turn the preceding observations into two searches.

1. **Fast inter-node links.** Profile operations and use a simulator to estimate the highest arrival rate meeting each phase's objective for a candidate parallel layout. Compare goodput per GPU, then replicate the selected instances to handle demand.
2. **Limited inter-node bandwidth.** The KV transfer for one layer only needs to reach its counterpart. Partition both instances into matching pipeline stages, place corresponding stages on the same node and search feasible within-node layouts. Replicate the resulting placement. This works even when two complete model copies would exceed one node's memory.

## What happens when traffic spikes

Section 4.3 sends incoming prompts to a short prefill queue and assigns decode work to a lightly loaded instance. The scheduler uses new-token counts to keep pipeline batches similar in duration. Short prompts can share a batch near $L_m$ and long prompts run individually.

The decode worker **pulls** KV state when it can accept it. Completed prompts can wait in prefill memory, protecting decode from a burst of simultaneous transfers. That buffer is finite. If decode stays overloaded, prefill eventually loses capacity too. A lasting workload change can trigger a new placement search. The paper discusses preemption and fault tolerance as further work, so neither should be assumed in this scheduling analysis.
