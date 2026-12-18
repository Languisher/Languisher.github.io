---
url: /blog/llm/moe-basics/
title: How Mixture-of-Experts Layers Route Tokens
content_lang: en
date: '2026-03-24T19:33:03.058Z'
author: Nan Lin
draft: false
tags:
- LLM
- LLM-MoE
categories:
- llm-basics
show_toc: true
aliases:
- /posts/moe-basics/
- /en/posts/moe-basics/
abbrlink: moe-basics
description: A sparse mixture-of-experts layer replaces a dense feed-forward network with a router and several expert networks.
---

A sparse mixture-of-experts layer replaces a dense feed-forward network with a router and several expert networks. A sparse router assigns each token to a subset of those experts. This lets total parameter count grow faster than the arithmetic per token.

![A router selects feed-forward networks for an input token](/media/posts/llm/Attachments/MoE-BaseStructure.png)

Expert parallelism places the experts on different devices. Their weights must still fit in aggregate, and moving tokens to their owners can be costly.

![Dispatch to expert ranks and combine the returned outputs](/media/posts/llm/Attachments/MoE-EP.png)

## Who chooses whom?

![Token choice and expert choice impose different constraints](/media/posts/llm/Attachments/MoE-TEMatch.png)

With token choice, each token selects a fixed number of experts. Expert loads vary. With expert choice, each expert selects tokens up to a quota and the number of experts serving a token can vary. Hash routing provides a simple baseline. A global assignment can enforce capacities but adds coordination.

### Top-k gating

![Selecting the highest-scoring experts for a token](/media/posts/llm/Attachments/MoE-TopK.png)

For input $u_t$ and expert vectors $e_i$, compute scores $s_{it}=e_i^\top u_t$. Let $S_t$ contain the top $k$ experts. One common convention normalizes over the selected set.

```math
g_{it}=\frac{e^{s_{it}}}{\sum_{j\in S_t}e^{s_{jt}}},\quad
h_t=u_t+\sum_{i\in S_t}g_{it}\operatorname{FFN}_i(u_t).
```

Other routers compute probabilities over all experts before selection. This matters for top-1 routing because a softmax over one entry is always one. Shared experts process every token alongside the routed experts.

### Expert size

![Finer segmentation gives more combinations at a fixed active width](/media/posts/llm/Attachments/MoE-ExpertSizes.png)

Splitting an FFN into narrower experts can increase the number of choices while keeping the total active intermediate width similar. More experts can also mean smaller matrix multiplications and more dispatch metadata.

## Training a discrete router

The top-k indices are discrete. Gradients can still pass through selected gate values. Policy-gradient methods can estimate a routing objective but add variance. A noisy router instead perturbs the scores during training, for example with $H_i=(xW_g)_i+\epsilon_i\operatorname{softplus}((xW_n)_i)$ and independent standard normal noise. Mask all but the top $k$ scores before softmax.

If the same few experts win repeatedly, other experts get little training data. The [Switch Transformer, v3](https://arxiv.org/abs/2101.03961v3), Section 2, adds a balancing term for top-1 routing.

```math
L_{\rm aux}=\alpha N\sum_i f_iP_i,\qquad
f_i=\frac1T\sum_t\mathbf1\{i=\arg\max_j p_j(x_t)\},\qquad
P_i=\frac1T\sum_t p_i(x_t).
```

The observed fraction $f_i$ measures hard assignments. The average probability $P_i$ supplies a differentiable signal. Device-level balance also depends on which experts share a rank.

## Executing the experts

![Grouping the rows routed to each expert](/media/posts/llm/Attachments/MoE-GEMM.png)

Group tokens by expert and run grouped or block-sparse matrix products. Fixed capacities simplify buffer sizing but can waste work on padding or overflow. A dropless implementation has to accommodate the actual assignment counts.

![Capacity limits can change which tokens an expert processes](/media/posts/llm/Attachments/MoE-Stochastic.png)

Noise and capacity competition can make a token's output depend on batch composition. Higher precision for the router and a penalty on large log-normalizers can help training stability. Small fine-tuning datasets also leave some experts with very few examples.

## Upcycling and the DeepSeek models

Upcycling starts from a trained dense model, copies FFN weights into experts, initializes a router and continues training. Identical experts reproduce the dense FFN initially if their active weights sum to one and no tokens are dropped.

[DeepSeekMoE](https://arxiv.org/abs/2401.06066v1), Section 3, combines fine-grained routed experts with shared experts. [DeepSeek-V2](https://arxiv.org/abs/2405.04434), Section 2.2, limits the number of devices a token visits and adds balancing objectives. [DeepSeek-V3](https://arxiv.org/abs/2412.19437), Section 2.1, adjusts a per-expert bias for selection while deriving mixture weights from the original affinities. It retains a small sequence-level balancing loss to guard against severe local imbalance.
