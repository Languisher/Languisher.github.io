---
url: /blog/llm-infra/inference-terms-basic/
title: A Glossary of LLM Inference
content_lang: en
date: '2026-03-03T15:19:05.177Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
categories:
- ai-infra
show_toc: true
aliases:
- /posts/inference-terms-basic/
- /en/posts/inference-terms-basic/
abbrlink: inference-terms-basic
description: I use the lifetime of a single request to connect the terms that appear in serving papers, engine code and benchmark reports.
---

I use the lifetime of a single request to connect the terms that appear in serving papers, engine code and benchmark reports.

## Request scheduling

**Prefill** processes the prompt and produces the logits used to sample the first output token. **Decode** uses the growing history to generate subsequent tokens. In [chunked prefill](/blog/llm-infra/chunked-prefill/), a long prompt advances over several iterations, so active streams can make progress between chunks.

![A long prompt split across forward passes](/media/posts/llm-infra/Attachments/ChunkedPrefill.png)

**Static batching** groups requests until the batch drains. Differences in prompt length produce padding, and differences in completion length leave vacant slots.

![Unequal request lengths in a fixed batch](/media/posts/llm-infra/Attachments/NaiveBatching.png)

**Continuous batching** changes membership between iterations. A finished request can release its slot while its neighbors continue.

![Reusing capacity during generation](/media/posts/llm-infra/Attachments/ContinuousBatchingGoal.png)

**Ragged batching** packs variable-length inputs together. Per-request offsets and causal bounds keep one conversation from attending to another.

![The equivalent mask for a packed batch](/media/posts/llm-infra/Attachments/RaggedBatching.png)

An engine can combine all three ideas by packing one step of active decodes alongside chunks of waiting prompts.

![A mixed batch over successive iterations](/media/posts/llm-infra/Attachments/ContinuousBatching.png)

## What the KV cache stores

At each layer a new query attends to earlier keys and uses the resulting weights to mix values. With causal masking, appending tokens leaves past keys and values unchanged.

![Reusing earlier key and value projections](/media/posts/llm-infra/Attachments/KVCacheMech.png)

![Adding one new position at a time](/media/posts/llm-infra/Attachments/KVCacheMechanism.png)

For $L$ layers, $S$ stored tokens, $H_{kv}$ KV heads, head width $d$ and $b$ bytes per element, the payload is $2LSH_{kv}db$ bytes. The factor of two counts keys and values. With 32 layers, 8 KV heads, width 128 and two-byte elements, each token costs 128 KiB. An 8,192-token prefix costs 1 GiB before allocator overhead. Grouped-query attention shares KV heads among query heads.

**PagedAttention** lets a request grow one logical block at a time. Its table points to physical blocks in a common pool.

![Fixed-size blocks in the cache](/media/posts/llm-infra/kv-cache-memory/Attachments/KVCacheBlock.png)

![Mapping logical positions to separate physical blocks](/media/posts/llm-infra/Attachments/PagedAttention.png)

**Copy-on-write** lets branches share immutable history. If a branch needs to change a shared partial block, it first copies the valid entries into private storage.

![Two continuations diverge after a shared prompt](/media/posts/llm-infra/Attachments/CopyOnWrite.png)

**RadixAttention** uses a radix tree to find reusable token prefixes. Splitting a tree edge at the divergence point lets two conversations share their common path. Eviction must respect active references. A matching suffix alone usually has different KV states because its preceding context changed.

![Branches in a prefix tree](/media/posts/llm-infra/Attachments/RadixAttention.png)

## Disaggregation

**PD disaggregation** places prefill and decode on separate workers. They can use different batch sizes and degrees of parallelism. The price is moving or sharing the prompt cache and coordinating queues. **EPD** adds an encoder stage, for example to encode an image before language-model prefill.

![Transferring state from prefill to decode](/media/posts/llm-infra/Attachments/PDPhase.png)

**Attention–FFN disaggregation** separates attention from feed-forward computation. In an MoE layer, a pool of expert workers can combine tokens from several attention workers. Communication now sits on the path through many layers, making traffic volume, synchronization and load balance particularly important.

![Activation transfers between the two worker pools](/media/posts/llm-infra/Attachments/AFDisaggregation.png)

## Producing several tokens per step

In **speculative decoding**, a cheap draft model proposes a continuation and the target evaluates several positions in one pass. Under exact speculative sampling, a proposed token with draft probability $q$ and target probability $p$ is accepted with probability $\min(1,p/q)$. At the first rejection, sample from the normalized positive part of $p-q$ over the vocabulary. If every proposal passes, the target can supply a bonus token. Savings depend on both acceptance and drafting cost.

![Verification of a proposed continuation](/media/posts/llm-infra/Attachments/SpeculativeDecoding.png)

## Precision and memory traffic

**W8A16** means eight-bit weights and sixteen-bit activations. An implementation might use INT8 weights and FP16 or BF16 activations. W4A16 and W8A8 make different trade-offs. Specify the number format, scale granularity and cache precision separately.

A straightforward attention implementation materializes the score matrix and then the probabilities in GPU memory.

![Separate score, softmax and output operations](/media/posts/llm-infra/Attachments/StandardAttention.png)

**FlashAttention** tiles those operations. A running maximum and normalizer let the kernel accumulate the output without storing the full score matrix in high-bandwidth memory.

![Tiled attention with online normalization](/media/posts/llm-infra/Attachments/FlashAttentionAlgo.png)

## Routing and output constraints

- **Data-parallel load balancing** assigns requests to model replicas. Queue length, work remaining and prefix locality can favor different replicas.
- **Expert-parallel load balancing** redistributes or replicates experts to reduce the time other ranks spend waiting for a busy rank.
- **Multi-LoRA serving** lets tenants select different low-rank updates while sharing the base model.
- **Guided decoding** restricts the next tokens to those allowed by a grammar or schema. A **tool call** describes a function and its arguments. The application still has to validate the arguments and execute the call.

## Reading a benchmark

Let a request start at $t_0$ and its $n$ tokens arrive at $t_1,\ldots,t_n$. Use the same clock and measurement boundary throughout.

![First-token delay and gaps between output tokens](/media/posts/llm-infra/Attachments/Benchmark.png)

| Metric | Measurement |
|---|---|
| Time to first token (TTFT) | $t_1-t_0$, including any queueing inside the measurement window |
| End-to-end latency | $t_n-t_0$ if completion coincides with the last token |
| Inter-token latency (ITL), or time between tokens | Each gap $t_i-t_{i-1}$ for $i>1$ |
| Mean time per output token after the first (TPOT) | $(t_n-t_1)/(n-1)$ for $n>1$ |

A single-token answer has no inter-token gap. Dividing end-to-end time by $n$ includes the first-token delay. Name that convention explicitly when comparing reports. A streaming chunk may also contain several tokens.

For a window of $\Delta t=t_{\rm end}-t_{\rm start}>0$, divide completed requests by $\Delta t$ for **QPS** and generated tokens by $\Delta t$ for output **TPS**. Summing concurrent request latencies double-counts wall time. Report incoming **RPS** separately, especially when the queue grows. State whether token throughput includes prompt tokens.

P90 and P99 describe quantiles. A P99 latency of one second means roughly 99% of observations took at most a second. A **service-level objective** might require 99% of requests to meet a latency threshold. For a minimum generation speed, examine the slow tail of the speed distribution. **Model FLOPs utilization** compares useful model operations per second with the corresponding theoretical peak.

## Sampling controls

Temperature rescales logits. Top-k limits the candidate count, top-p limits it by cumulative mass, and min-p compares each candidate with the most likely token. Frequency penalties grow with the number of occurrences. Presence penalties apply once per distinct token. Repetition penalties often scale previously seen logits according to their sign. Beam search tracks several partial sequences. See [sampling examples](/blog/llm/llm-infra-sampling/) for the differences.

## Related reading

- [Sarathi](https://arxiv.org/abs/2308.16369)
- [vLLM](https://arxiv.org/abs/2309.06180)
- [SGLang and RadixAttention](https://arxiv.org/pdf/2312.07104)
- [Separating attention and feed-forward computation](https://zhuanlan.zhihu.com/p/1952393747112367273) (in Chinese)
- [FlashAttention from First Principles](/blog/llm-infra/attention/flash-attention-v1/)
- [LLM inference terminology](https://zhuanlan.zhihu.com/p/1983137653336585901) (in Chinese)
- [Key metrics for LLM inference](https://bentoml.com/llm/inference-optimization/llm-inference-metrics)
