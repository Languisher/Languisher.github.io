---
url: /blog/llm-infra/pdd/batch-processing/
title: Why Batching Helps Some Transformer Layers More Than Others
content_lang: en
date: '2026-05-06T09:16:25.358Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Prefill and Decode Disaggregation
categories:
- pd-disaggregation
- ai-infra
show_toc: true
aliases:
- /posts/batch-processing/
- /en/posts/batch-processing/
abbrlink: batch-processing
description: One decode step can read nearly the same model weights for one request or for many.
---

One decode step can read nearly the same model weights for one request or for many. Attention has a different cost because each request brings its own history.

## Counting useful work per byte

Let $b$ denote the batch size, $s$ the prompt length, $h$ the hidden width and $d$ the width of one head. Use two-byte elements, count two FLOPs per multiply-add and assume each input is read once.

![Independent attention products for different heads and requests](/media/posts/llm-infra/Attachments/Multi-Head.png)

For each batch element and head, the score product is $QK^\top$. A batched matrix multiply executes many independent products. A dense projection instead flattens token rows and multiplies them by one shared weight matrix.

![Shapes and arithmetic intensity through a Transformer block](/media/posts/llm-infra/pdd/Attachments/transformer-arithmetic-intensity-calculation.svg)

## Prefill

For a square projection with $m=bs$ rows, the work is $2mh^2$ FLOPs and the traffic estimate is $2(2mh+h^2)$ bytes. Hence

```math
I_{\rm linear}=\frac{mh}{2m+h}.
```

It grows roughly with $bs$ for small $m$ and approaches $h/2$ for large $m$. For a single head's score product the corresponding estimate is $s^2d/(2sd+s^2)$ when the scores are materialized. Both work and traffic scale with the number of independent heads and requests, so $b$ cancels. A tiled attention kernel changes the intermediate traffic.

## Decode

Set $m=b$ for the projection. Weight reuse now depends directly on the number of active sequences. For one query over $s$ cached keys and values, the two attention products do roughly $4sd$ FLOPs and read about $4sd$ bytes of KV per head. The ratio remains near one as more independent requests join. Shared KV heads and quantized caches change this estimate.

## Checking against layer measurements

[Dense-layer throughput as batch size increases](https://abcdabcd987.com/images/20230513-transformer-batching/throughput-flop-dense-init.svg)

A projection can process more rows in nearly the same time while bandwidth dominates. Once compute saturates, its latency grows too.

[Score-product throughput at different context lengths](https://abcdabcd987.com/images/20230513-transformer-batching/throughput-flop-qk-init-h4096.svg)

Short attention products can benefit from more parallel work. For a long history, adding another independent sequence may simply add another large cache read. Aggregate throughput and per-step latency must be measured separately.

## What changes with speculative decoding?

Verifying $k$ draft tokens together gives the target several rows per request. It can reuse weights and potentially reuse parts of the KV history. A rejection discards later candidates, and the draft model has already paid to produce them.

Under the independent constant-acceptance approximation in [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), Section 3, a round emits at least one token and up to $k+1$ including the bonus. With acceptance probability $a$,

```math
E[N]=1+a+\cdots+a^k,\qquad
\text{speedup}\approx\frac{E[N]\,T_{\rm single}}
{kT_{\rm draft}+T_{\rm verify}+T_{\rm overhead}}.
```

At $k=3$ and $a=0.8$, the expected output is 2.952 tokens. A round costing twice an ordinary target step yields about $1.48\times$ speedup in this model. If the target batch already saturates the GPU, verification can cost enough to eliminate the gain.

## Related reading

- [Using the Roofline Model to Find Performance Bottlenecks](/blog/llm-infra/roofline-model/)
- [Measuring the effects of batching in GPT inference](https://abcdabcd987.com/2023/05/13/transformer-batching/) (in Chinese)
- [Potentials of Multitenancy Fine-Tuned LLM Serving](https://le.qun.ch/en/blog/2023/09/11/multi-lora-potentials/)
