---
url: /blog/llm-infra/parallel/deepspeed-ulysses/
title: How DeepSpeed-Ulysses Distributes Long Sequences
content_lang: en
date: '2026-04-19T09:51:46.458Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Parallelism
categories:
- llm-parallelism
- ai-infra
show_toc: true
aliases:
- /posts/deepspeed-ulysses/
- /en/posts/deepspeed-ulysses/
abbrlink: deepspeed-ulysses
description: Splitting a sequence across ranks is easy for a tokenwise MLP.
---

Splitting a sequence across ranks is easy for a tokenwise MLP. Attention presents a harder problem. The query at one position may need keys and values held by every rank.

## Exchange sequence shards for heads

For a single head, the coefficient of value $j$ in output $i$ is

```math
\alpha_{ij}=\frac{\exp(q_i^\top k_j/\sqrt d)}
{\sum_{t\in\mathcal V_i}\exp(q_i^\top k_t/\sqrt d)},\quad j\in\mathcal V_i.
```

Here $\mathcal V_i$ contains the keys visible to query $i$. Normalizing independently on each rank would give different denominators. Heads, on the other hand, can compute attention independently before the output projection.

[DeepSpeed-Ulysses, v2](https://arxiv.org/abs/2309.14509v2), Section 3.1, uses two all-to-all exchanges to exploit that independence.

1. With $P$ ranks, each starts with $S/P$ tokens and projects all $H$ heads locally.
2. Split the projected heads by destination. After all-to-all, each rank holds $S$ positions for $H/P$ heads.
3. Compute attention on the full sequence for those heads, preserving the original positions and mask.
4. Reverse the exchange. Each rank again holds all heads for its local sequence slice.

![Changing the sharded dimension before and after attention](/media/posts/llm-infra/parallel/Attachments/Ulysses.png)

For 8,192 positions, 32 heads and four ranks, the local layout changes from 2,048 positions by 32 heads to 8,192 by eight. This simple layout assumes divisible head counts. Grouped-query attention can impose additional constraints on how KV heads are distributed.

## When to pay for the exchanges

This is a way to distribute long-context work and storage. If one device already holds the history and the goal is to interleave a long prompt with other requests, [chunked prefill](/blog/llm-infra/chunked-prefill/) may suffice without either collective. Balancing unrelated requests across replicas is a separate scheduling problem.

## Related reading

- [From Mean Pooling to Self-Attention](/blog/llm/llm-basic-1/)
- [Ulysses in inference](https://zhuanlan.zhihu.com/p/1995776941110878482) (in Chinese)
