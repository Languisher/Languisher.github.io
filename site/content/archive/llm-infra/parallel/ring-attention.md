---
url: /blog/llm-infra/parallel/ring-attention/
title: Ring Attention and Distributed Softmax
content_lang: en
date: '2026-04-21T20:10:59.494Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-Attention
categories:
- ai-infra
show_toc: true
aliases:
- /posts/ring-attention/
- /en/posts/ring-attention/
abbrlink: ring-attention
description: A rank can keep its own queries and still attend to the full sequence.
---

A rank can keep its own queries and still attend to the full sequence. The trick is to send blocks of keys and values around a ring and maintain a partial result for each local query.

## What must cross a rank boundary

```math
\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^T}{\sqrt{ d }} \right).V
```

The row denominator depends on all visible keys. Gathering the entire KV sequence on each device would erase much of the memory benefit of sharding. [Ring Attention, v4](https://arxiv.org/abs/2310.01889v4), Section 3 and Algorithm 1, instead circulates one KV block at a time.

![Blockwise attention with point-to-point communication](/media/posts/llm-infra/parallel/Attachments/RingAttentionPaper.png)

## A four-rank example

Rank 0 starts with queries and KV for block 0. If each rank sends to its successor, rank 0 processes blocks 0, 3, 2 and 1. Its queries never move. While computing with the current block, it sends that block and receives the next one into a separate buffer.

![Query ownership stays fixed as KV blocks rotate](/media/posts/llm-infra/parallel/Attachments/RingAttentionExplain.png)

For each query store $(m,l,u)$, the maximum, shifted sum and shifted value numerator. Let the incoming block contribute $(m_b,l_b,u_b)$. Put $M=\max(m,m_b)$ and update

```math
(l',u')=e^{m-M}(l,u)+e^{m_b-M}(l_b,u_b),\qquad m'=M.
```

After the last block, return $u/l$. Ignore empty contributions. For causal attention, use global positions to skip future keys while preserving the communication schedule needed by other ranks.

Each rank holds only a sequence shard plus temporary buffers. Communication overlaps computation only if there is enough independent work and the links can keep up. In contrast, [Ulysses](/blog/llm-infra/parallel/deepspeed-ulysses/) exchanges sequence shards for head shards in two collectives.

## Related reading

- [Deriving Online Softmax](/blog/llm-infra/online-softmax/)
- [A guide to Ring Attention](https://zhuanlan.zhihu.com/p/660354607) (in Chinese)
