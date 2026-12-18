---
url: /blog/llm/llm-basic-1/
title: From Mean Pooling to Self-Attention
content_lang: en
date: '2026-03-01T15:24:05.272Z'
author: Nan Lin
draft: false
tags:
- LLM-Attention
categories:
- llm-basics
show_toc: true
aliases:
- /posts/llm-basic-1/
- /en/posts/llm-basic-1/
lastmod: '2026-05-06T07:07:35.000Z'
abbrlink: llm-basic-1
description: How should a model turn a sentence into a vector? An average is a natural starting point.
---

How should a model turn a sentence into a vector? An average is a natural starting point. The problem is that the useful parts of a sentence depend on what we want to know.

## From tokens to a sentence

A tokenizer converts text into token IDs $t_1,\ldots,t_n$. An embedding table $E\in\mathbb R^{|\mathcal V|\times d}$ maps each ID to a row $x_i=E[t_i]$. These are token embeddings. An RNN turns them into contextual states by reading the sequence in order.

```math

h_i = \mathrm{RNN}(x_i, h_{i-1}),
```

Mean pooling gives every state equal weight.

```math
h_{\text{sentence}} = \frac{1}{n} \sum_{i=1}^{n} h_i
```

![Averaging the hidden states of an RNN](/media/posts/llm/Attachments/mean-pooling-rnn.png)

Suppose we want to translate a particular word. Some source positions may matter much more than others. We would like the weights to change as the translation progresses.

## A lookup with soft weights

![A table associates keys with values](/media/posts/llm/Attachments/lookup-table.png)

An ordinary lookup returns the value at a matching key. Attention compares a **query** to each **key** and takes a weighted average of the corresponding **values**. Keys determine which entries match. Values determine what comes back.

![A query assigns a different weight to each value](/media/posts/llm/Attachments/attention-illu.png)

For a query $q_i$ and keys of width $d_k$, define

```math
s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}},\quad
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_t\exp(s_{it})},\quad
o_i=\sum_j\alpha_{ij}v_j.
```

Under an idealized independent unit-variance model, a dot product has variance $d_k$. Dividing by $\sqrt{d_k}$ keeps scores on a comparable scale across head widths. Stack the vectors as rows to compute all outputs at once.

```math
O=\operatorname{softmax}_{\rm row}\left(QK^\top/\sqrt{d_k}\right)V.
```

![Each row shows how one translation query distributes weight over source positions](/media/posts/llm/Attachments/attention_alignment.png)

A dark cell indicates a high attention weight. Such plots can reveal alignment patterns, but the eventual prediction also depends on value vectors, other heads, residual paths and later layers.

## Self-attention

In cross-attention, queries can come from the decoder and keys and values from an encoder. Self-attention derives all three from the same sequence.

```math
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
```

With $n$ tokens, one head forms an $n\times n$ score matrix and returns $n$ vectors of width $d_v$. Multi-head attention concatenates the head outputs and applies a learned projection.

## Where position enters

Unmasked self-attention without positional signals is permutation equivariant. Permuting the input rows permutes the corresponding outputs. We need some way to tell the model where tokens occurred.

### Sinusoidal and learned embeddings

Add a position vector $p_i$ to each input. A sinusoidal encoding uses different frequencies for pairs of coordinates.

```math
p_{i,2j}=\sin(i/10000^{2j/d}),\qquad
p_{i,2j+1}=\cos(i/10000^{2j/d}).
```

![Neighboring coordinates encode position at different frequencies](/media/posts/llm/Attachments/sin_pe.png)

Alternatively, learn one row per position in a table. The model learns how to use those entries during training. Positions beyond that table need an extension policy.

### Rotary position embeddings

I want a score that depends on the distance between two positions. A rotation in a plane gives exactly the identity we need.

```math
R_i =
\begin{bmatrix}
\cos \theta_i & -\sin \theta_i \\
\sin \theta_i & \cos \theta_i
\end{bmatrix}, \quad
\theta_i = i \omega
```

![Rotating queries and keys by angles proportional to their positions](/media/posts/llm/Attachments/rope_rotation.png)

Rotations preserve lengths, and $R_i^\top=R_{-i}$. With a fixed frequency,

```math
\langle R_i x, R_j y \rangle = \langle x, R_{j-i} y \rangle
```

The inner product sees the relative offset. A single plane repeats when $(i-j)\omega$ is a multiple of $2\pi$. Use multiple planes with different frequencies, for example $\omega_k=10000^{-2k/d}$ for $k=0,\ldots,d/2-1$.

![Independent rotations in pairs of head coordinates](/media/posts/llm/Attachments/rope_highdim.png)

In column-vector notation, stack these rotations into a block-diagonal matrix and apply it after projection.

```math
\begin{align}
f_{Q}(x_m, m) &= R_{\Theta, m}^d W_{Q} x_m \\
f_{K}(x_m, m) &= R_{\Theta, m}^d W_{K} x_m
\end{align}
```

This is the construction in [RoFormer, v5](https://arxiv.org/abs/2104.09864v5), Section 3.2. The standard formulation rotates queries and keys. The values still carry the content to be mixed.

## What the feed-forward layer adds

With fixed mixing matrices $A_1,A_2$, two linear mixing steps reduce to $A_2A_1XW_1W_2$. The coefficient linking input $k$ to output $i$ is $\sum_j(A_2)_{ij}(A_1)_{jk}$. Real attention weights depend on the input through a softmax. Two attention layers therefore cannot generally collapse into one.

A positionwise MLP provides another nonlinear transformation, this time across the features of each token. A simple example is $W_2\operatorname{ReLU}(W_1o_i+b_1)+b_2$.

![An MLP transforms the features at each position independently](/media/posts/llm/Attachments/attention_nonlinear.png)

## Keeping the future hidden

The hidden state at position $i$ predicts the next token, so it may use positions up to and including $i$. Mask the **scores before softmax**.

```math
s'_{ij}=\begin{cases}s_{ij},&j\le i,\\-\infty,&j>i.\end{cases}
```

![The upper triangle is invisible to each causal query](/media/posts/llm/Attachments/attention_futuremasking.png)

After normalization the masked entries have weight zero. A serving kernel can enforce the same rule by restricting which keys it reads.

## Related reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
