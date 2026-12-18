---
url: /blog/llm-infra/online-softmax/
title: Deriving Online Softmax
content_lang: en
date: '2026-04-20T15:55:30.843Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Mathematics
categories:
- ai-infra
show_toc: true
aliases:
- /posts/online-softmax/
- /en/posts/online-softmax/
abbrlink: online-softmax
description: The expensive part of softmax for a long row is reading that row repeatedly.
---

The expensive part of softmax for a long row is reading that row repeatedly. We can combine the pass that finds the maximum with the pass that computes the denominator.

## A stable starting point

Subtracting the same number from every logit leaves the ratios unchanged. Choose the maximum so every exponential of a finite logit is at most one.

```math
m(x) := \max_{i}x_{i}, \quad \text{softmax}(x) := \frac{\begin{bmatrix}
\dots  & e^{x_{i}-m(x) } & \dots
\end{bmatrix}}{\sum_{j=1}^d e^{x_{j}-m(x)}} \in \mathbb{R}^d
```

For the first $k$ entries, write $m_k$ for the maximum and $l_k=\sum_{i=1}^k e^{x_i-m_k}$ for the shifted sum. A conventional implementation reads the row once for $m$, again for $l$, and once more to emit the probabilities.

## Updating the denominator in one pass

Initialize $m_1=x_1$ and $l_1=1$. If the next value increases the maximum, every existing exponential changes by exactly the same factor. Factor it out of the sum.

```math
\begin{align}
m_{j}(x) &:= \max{(m_{j-1}(x), x_{j})}  \\
l_{j}(x) &:= l_{j-1}(x) \times \boxed{e^{m_{j-1}(x) - m_{j}(x)}} + e^{x_{j }-m_{j}(x)}
\end{align}
```

The boxed multiplier equals one when the maximum stays put. For logits $[2,1,4]$, the state after two entries is $(2,1+e^{-1})$. The third entry changes it to $(4,(1+e^{-1})e^{-2}+1)$. Now the second pass emits all three probabilities. A consumer that only needs a weighted sum can carry a numerator as well and skip that pass.

![Streaming updates for the maximum and exponential sum](/media/posts/llm-infra/Attachments/OnlineSoftmaxAlgo.png)

## Merging partial rows

Split the row into disjoint chunks. Compute a maximum and shifted sum for each chunk independently.

```math
m^{(i)} := \max_{1\le t\le k} x_t^{(i)},
```

```math
l^{(i)} := \sum_{t=1}^{k} e^{x_t^{(i)} - m^{(i)}}.
```

For chunks $a$ and $b$, their unshifted sums add.

```math
e^m l = e^{m_a} l_a + e^{m_b} l_b.
```

Divide by $e^m$ to obtain the merge rule. This derivation uses the unshifted exponential only as an algebraic device. Evaluating it in the kernel would bring back the overflow problem.

```math
\boxed{
m = \max(m_a,m_b), \qquad
l = l_a e^{m_a-m} + l_b e^{m_b-m}.
}
```

The state represents the same union of entries regardless of the reduction tree. This makes the merge associative in exact arithmetic. Floating-point rounding can still vary with reduction order. Skip empty or fully masked chunks so the implementation never evaluates $-\infty-(-\infty)$.

## Recovering the result

```math
\boxed{\operatorname{softmax}(x)_j
=
\frac{e^{x_j-m}}{l}.}
```

In [FlashAttention](/blog/llm-infra/attention/flash-attention-v1/), apply the same rescaling factors to partial value sums. In [Flash-Decoding](/blog/llm-infra/attention/flash-decoding/), distribute the chunks across thread blocks and merge their results in a reduction.

## Related reading

- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
