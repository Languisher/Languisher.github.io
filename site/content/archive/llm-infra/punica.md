---
url: /blog/llm-infra/punica/
title: How Punica Batches Multiple LoRA Adapters
content_lang: en
date: '2026-05-04T09:48:36.969Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-LoRA
categories:
- ai-infra
show_toc: true
aliases:
- /posts/punica/
- /en/posts/punica/
abbrlink: punica
description: A serving batch can share the expensive base projection even when each request selects a different adapter.
---

A serving batch can share the expensive base projection even when each request selects a different adapter. The difficulty lies in the small projections that remain.

## From a model update to a batch

For a fixed mixture of adapters one can write

```math
h = Wx, \quad W = W_0 + \sum_i \alpha_i \Delta W_i
```

In a multi-tenant batch, the coefficient vector can differ across rows. Assume one adapter per request and fold its scale into $B$. For input column $x_j$ and adapter ID $\ell_j$, the correction is

```math
h_j = B_{\ell_j}(A_{\ell_j} x_j)
```

The output also includes $W_0x_j$. A direct implementation for a matrix of input columns looks like this.

```python
result = W0 @ x
for j, adapter in enumerate(adapter_ids):
    result[:, j] += B[adapter] @ (A[adapter] @ x[:, j])
```

This loop can launch many tiny kernels. The base multiplication is efficient, yet the adapter path can dominate launch time.

## Segmented matrix–vector multiplication

[Punica, v1](https://arxiv.org/abs/2310.18547v1), Section 4 and Figures 3–4, groups rows using the same weights into contiguous segments. A segment descriptor identifies the row interval and its weight matrix. For adapter IDs A, A, B, C, C the boundaries are 0, 2, 3 and 5.

SGMV-shrink projects all segments into their low-rank spaces. SGMV-expand projects the intermediate rows back to output width and accumulates the corrections. Each operation can process multiple adapters in one launch. Shrink and expand have different shapes and kernel schedules. No dense copy of the adapted base matrix is required for each tenant.

## Related reading

- [LoRA, Low-Rank Approximation and Multi-Adapter Serving](/blog/llm/lora/)
