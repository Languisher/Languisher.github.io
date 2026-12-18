---
url: /blog/llm/lora/
title: LoRA, Low-Rank Approximation and Multi-Adapter Serving
content_lang: en
date: '2026-05-04T09:06:50.273Z'
author: Nan Lin
draft: false
tags:
- LLM-LoRA
categories:
- llm-basics
show_toc: true
aliases:
- /posts/lora/
- /en/posts/lora/
abbrlink: lora
description: Fine-tuning a linear layer means learning how its action on an input should change.
---

Fine-tuning a linear layer means learning how its action on an input should change. Let $W_0$ be a frozen $d\times k$ matrix and $\Delta W$ the update.

```math
	h = (W_{0}+ \Delta W)x
```

A free update has $dk$ trainable entries. Can we express the useful change with fewer parameters?

## Why a low-rank approximation works

Suppose we already know a full update. Write its singular value decomposition with singular values in decreasing order.

```math
\Delta W = U \Sigma V^{T}
```

Because the singular vectors form orthonormal bases, the squared Frobenius norm is the sum of squared singular values. A rank-$r$ approximation $C$ has a column space of dimension at most $r$. Let $P$ project onto that space. Orthogonality gives

```math
\|\Delta W-C\|_F^2
=\|(I-P)\Delta W\|_F^2+\|P\Delta W-C\|_F^2.
```

For a fixed space the best choice is $C=P\Delta W$. To choose the space, maximize the captured energy $\sum_i\sigma_i^2\|Pu_i\|^2$. The weights lie between zero and one and sum to at most $r$. Their weighted sum is largest when the projector keeps the leading left singular vectors. This yields

```math
\Delta W \approx U_r \Sigma_r V_r^{T}
```

The residual energy is $\sum_{i>r}\sigma_i^2$. One possible factorization is $B=U_r\Sigma_r$ and $A=V_r^\top$. Rapid singular-value decay makes this approximation attractive.

## Learning the factors directly

[LoRA, v2](https://arxiv.org/abs/2106.09685v2), Section 4.1, trains the factors directly with the base weights frozen. There is no need to obtain a fully fine-tuned matrix first.

```math
\Delta W = BA, \quad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}, \; r \ll \min(d, k)
```

```math
h = (W_0 + \Delta W)x = W_0x + BAx
```

A scale such as $\alpha/r$ can multiply the adapter output. Initializing one factor to zero and the other randomly starts the layer at its pretrained function. The trainable count is $r(d+k)$. For a square layer of width 4,096 and rank eight, this is 65,536 parameters compared with 16,777,216 in the full matrix.

## Two variants

- [QLoRA, v1](https://arxiv.org/abs/2305.14314v1), Section 3, stores the frozen base model in four-bit form and backpropagates through it to train adapters. The storage format and the arithmetic precision are separate choices.
- [DoRA, v6](https://arxiv.org/abs/2402.09353v6), Section 4, separates weight magnitude and direction. It trains magnitudes and uses a low-rank update to adapt the directional component. Normalizing that component changes how the update acts on the base weights.

## Sharing a base model

One service can select a code adapter for one request and a dialogue adapter for another. Both use the same base weights. [Punica](/blog/llm-infra/punica/) shows how to batch the different low-rank projections.

A second use case is blending compatible updates within one request.

```math
W = W_0 + \sum_i \alpha_i \Delta W_i
```

The coefficients can be fixed or chosen per input. A one-hot vector selects one adapter. Multiple nonzero coefficients create a new update whose quality needs evaluation. For a fixed blend one can merge the matrices in advance. Keeping them separate makes switching inexpensive.

## Related reading

- [LoRA and multi-adapter inference](https://zhuanlan.zhihu.com/p/1984729458444363168) (in Chinese)
