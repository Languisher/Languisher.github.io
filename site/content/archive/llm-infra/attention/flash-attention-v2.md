---
url: /blog/llm-infra/attention/flash-attention-v2/
title: How FlashAttention-2 Divides the Work
content_lang: en
date: '2026-04-21T21:01:48.565Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-Attention
categories:
- ai-infra
show_toc: true
aliases:
- /posts/flash-attention-v2/
- /en/posts/flash-attention-v2/
lastmod: '2026-04-22T14:44:00.000Z'
abbrlink: flash-attention-v2
description: FlashAttention removes the need to materialize a full attention matrix.
---

FlashAttention removes the need to materialize a full attention matrix. Two costs remain visible in the forward pass. Updating normalized outputs takes scalar work, and a small batch may leave too few thread blocks to occupy the GPU.

![Intermediate arrays in the original attention computation](/media/posts/llm-infra/attention/Attachments/StandardAttentionImplementation.png)

![The normalized output update in FlashAttention](/media/posts/llm-infra/attention/Attachments/FlashAttentionV1Deduction.png)

## Delay the division

Let $m_i$ and $l_i$ be a tile's running row maxima and shifted sums. In the [first algorithm](/blog/llm-infra/attention/flash-attention-v1/), every update reconstructs a numerator from a normalized output, adds a rescaled contribution and divides again.

Instead, keep the numerator $N_i$. Compute $m_i^{\rm new}$ first, then exponentiate the current tile relative to that maximum. This gives the new term directly in the correct units.

```math
\begin{cases}
\boxed{\tilde{P}_{ij}^{(\text{FA2})} = \exp(S_{ij}-m_{i}^\text{new})}  \\
\Phi_i
=
\operatorname{diag}\!\big(e^{m_i - m_i^{\text{new}}}\big)\, N_i
\\
\Delta_i
=
\operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{\text{new}}}\big)\, \tilde{O}_{ij}  \implies \boxed{\Delta_{i}= \tilde{P}_{ij}^{(\text{FA2})} V_{j}}
\\
\boxed{
N_i^{\text{new}} = \Phi_i + \Delta_i
}
\end{cases}
```

The old sum is scaled by the same factor as the old numerator. Add the row sums of the new exponentials to it. Only after the last key tile do we divide.

```math
\boxed{O_i = \operatorname{diag}(l_i)^{-1} N_i}
```

![Accumulating the unnormalized numerator in the forward loop](/media/posts/llm-infra/attention/Attachments/FAV2.png)

Saving the row log-sum-exp $m_i+\log l_i$ suffices to reconstruct probabilities in the backward pass. These changes reduce scalar work, which can be expensive relative to Tensor Core matrix multiplication.

## Change the loop order

In the forward pass, a thread block owns a query tile and iterates over the required KV tiles. Different query rows have independent normalization states. The launch therefore gains another parallel dimension.

```math
(b, h) \quad \rightarrow \quad (b, h, \text{Q-block})
```

![Parallel work across the sequence as well as batches and heads](/media/posts/llm-infra/attention/Attachments/FlashAttentionV2ThreadBlock.png)

For causal attention, a query tile can skip all keys strictly beyond its last position. Tiles entirely in the past need no per-element causal comparison. Only tiles crossing the boundary need a triangular mask.

## Partition the work inside a block

![Slicing keys versus slicing queries across warps](/media/posts/llm-infra/attention/Attachments/FlashAttentionV2WarpPartitioning.png)

With sliced K, each warp contributes a partial result to the same output rows. The warps exchange intermediate data and reduce it. With sliced Q, each warp owns different query rows and reads shared keys and values. It can finish its own output rows, saving synchronization and shared-memory traffic.

The forward algorithm and work partitioning are described in [FlashAttention-2, v1](https://arxiv.org/abs/2307.08691v1), Section 3. A one-token query leaves little scope for this sequence parallelism, which motivates [splitting the keys during decode](/blog/llm-infra/attention/flash-decoding/).

## Related reading

- [Deriving Online Softmax](/blog/llm-infra/online-softmax/)
- [A visual guide to FlashAttention-2](https://zhuanlan.zhihu.com/p/691067658) (in Chinese)
