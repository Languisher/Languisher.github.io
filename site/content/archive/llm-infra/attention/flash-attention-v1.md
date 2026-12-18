---
url: /blog/llm-infra/attention/flash-attention-v1/
title: FlashAttention from First Principles
content_lang: en
date: '2026-03-04T18:11:44.306Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-Attention
categories:
- ai-infra
show_toc: true
aliases:
- /posts/flash-attention-v1/
- /en/posts/flash-attention-v1/
lastmod: '2026-05-01T15:32:25.000Z'
abbrlink: flash-attention-v1
---

The attention output has only $Nd$ entries per head. The obvious implementation writes two intermediate arrays with $N^2$ entries each. FlashAttention changes which of those results need to travel through high-bandwidth memory.

![Comparing memory traffic in standard and tiled attention](/media/posts/llm-infra/attention/Attachments/FlashAttentionvsStandardAttention.png)

## Why a straightforward implementation moves so much data

For one head compute scores $S=QK^\top/\sqrt d$, apply the mask, normalize each row to get $P$, then return $PV$. Separate kernels can write scores and probabilities to HBM and read them back.

![Materializing scores and probabilities between kernels](/media/posts/llm-infra/attention/Attachments/StandardAttentionImplementation.png)

![The original algorithm with a loop over key and value blocks](/media/posts/llm-infra/attention/Attachments/FlashAttentionAlgo1.png)

The obstacle to simple tiling is the denominator of softmax. A row can span several tiles. Normalizing each tile independently and adding the answers gives every tile equal total weight, even if one contains all the large scores.

![A row of scores shares one normalization constant](/media/posts/llm-infra/attention/Attachments/SoftmaxIllu.png)

## Tiling a product

[Animation of the tiled computation](https://miro.medium.com/v2/resize:fit:700/1*L1EnFbS2jq6rFTA9_cXrbg.gif)

Consider a product with the second input transposed.

```math
C = A B^\top, \quad A, B \in \mathbb{R}^{N \times d}, \qquad C \in \mathbb{R}^{N \times N}.
```

Split the rows of $A$ into groups of $d_A$ and those of $B$ into groups of $d_B$. Ignoring a possible shorter last group, each output tile is independent.

```math
C_{ij} \in \mathbb{R}^{d_A \times d_B}, \qquad
C_{ij} = A_i B_j^\top .
```

![Reading two row tiles to form one output tile](/media/posts/llm-infra/attention/Attachments/Tiling.png)

In attention we load a block of query rows and a block of key and value rows into fast on-chip storage.

```math
Q_i \in \mathbb{R}^{B_r \times d}, \quad
K_j, V_j \in \mathbb{R}^{B_c \times d}.
```

![Shapes of the query, key and value tiles](/media/posts/llm-infra/attention/Attachments/FlashAttentionTiling.png)

![Traversing the score matrix one tile at a time](/media/posts/llm-infra/attention/Attachments/TilingInFlashAttention.png)

The score tile has shape $B_r\times B_c$. In what follows $S_{ij}$ includes scaling and any mask. For causal attention we can skip tiles entirely above the diagonal and mask individual entries along the boundary.

## Making softmax work across tiles

The [online softmax recurrence](/blog/llm-infra/online-softmax/) keeps one maximum and one shifted sum per query row. We also keep an output vector per row.

```math
m_i \in \mathbb{R}^{B_r}, \quad
l_i \in \mathbb{R}^{B_r}, \quad
O_i \in \mathbb{R}^{B_r \times d}.
```

![Updating the normalization state as key tiles arrive](/media/posts/llm-infra/attention/Attachments/OnlineSoftmaxInFlashAttention.png)

Initially $m_i=-\infty$, $l_i=0$ and $O_i=0$. For each row with valid keys, compute local statistics. A row with no valid keys in this tile keeps its old state.

```math
\begin{cases}
\tilde{m}_{ij} &= \operatorname{rowmax}(S_{ij}) \in \mathbb{R}^{B_r}, \\
\tilde{P}_{ij} &= \exp\big(S_{ij} - \tilde{m}_{ij}\big)
\in \mathbb{R}^{B_r \times B_c}, \\
\tilde{l}_{ij} &= \operatorname{rowsum}(\tilde{P}_{ij})
\in \mathbb{R}^{B_r}.
\end{cases}
```

Subtracting a vector here means broadcasting one scalar across each row. Rescale both the old sum and the tile sum to the larger maximum.

```math
\begin{cases}
m_i^{\text{new}} &= \max(m_i, \tilde{m}_{ij}) \in \mathbb{R}^{B_r}, \\
l_i^{\text{new}} &=
l_i \odot e^{m_i - m_i^{\text{new}}}
+
\tilde{l}_{ij} \odot e^{\tilde{m}_{ij} - m_i^{\text{new}}}
\in \mathbb{R}^{B_r}.
\end{cases}
```

![The statistics maintained by Algorithm 1](/media/posts/llm-infra/attention/Attachments/FlashAttentionAlgo1.png)

## Recovering the output, step by step

The new tile contributes an unnormalized weighted sum.

```math
\tilde{O}_{ij} = \tilde{P}_{ij} V_j \in \mathbb{R}^{B_r \times d}.
```

The previous output has already been divided by the old denominator. Undo that division.

```math
N_i = \operatorname{diag}(l_i)\, O_i.
```

![Derivation of the correction factors for both contributions](/media/posts/llm-infra/attention/Attachments/FlashAttentionV1Deduction.png)

Call the rescaled old numerator $\Phi_i$ and the new contribution $\Delta_i$. Products inside the diagonal operator are elementwise.

```math
\begin{cases}
\Delta_i
=
\operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{\text{new}}}\big)\,
\tilde{O}_{ij}. \\
\Phi_i
=
\operatorname{diag}\!\big(e^{m_i - m_i^{\text{new}}}\big)\,
N_i
=
\operatorname{diag}\!\big(l_i\, e^{m_i - m_i^{\text{new}}}\big)\, O_i. \\
\boxed{O_i^{\text{new}}
=
\operatorname{diag}(l_i^{\text{new}})^{-1}
\big(\Phi_i + \Delta_i\big)
\in \mathbb{R}^{B_r \times d}.}
\end{cases}
```

This is why we need only a row of statistics alongside each output row. Once the value contribution is accumulated, the score tile can be discarded. The next tile may change the denominator, but the rescaling accounts for every score seen so far.

## What changes in training

[FlashAttention, v2](https://arxiv.org/abs/2205.14135v2), Section 3.1 and Algorithm 1, keeps a KV tile on chip while visiting query tiles. The backward pass reconstructs probability tiles from saved row statistics and inputs. This trades recomputation for less HBM traffic. Dense attention still evaluates quadratically many query–key pairs and has the same mathematical result up to numerical rounding.

## Related reading

- [FlashAttention — Visually and Exhaustively Explained](https://medium.com/ai-advances/flashattention-visually-and-exhaustively-explained-d6124670f7fb)
- [Flash Attention](https://huggingface.co/docs/text-generation-inference/en/conceptual/flash_attention)
