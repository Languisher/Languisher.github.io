---
url: /blog/llm-infra/parallelize-method/
title: Choosing Parallelism for Transformer Models
content_lang: en
date: '2026-04-17T06:09:48.500Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Parallelism
categories:
- ai-infra
show_toc: true
aliases:
- /posts/parallelize-method/
- /en/posts/parallelize-method/
abbrlink: parallelize-method
description: To understand a distributed layout, I track what each rank owns between layers and what it must exchange before the next operation.
---

To understand a distributed layout, I track what each rank owns between layers and what it must exchange before the next operation.

## Data parallelism

Replicas process different examples. In training, DDP synchronizes gradients so replicas can perform the same update. In inference, independent replicas can serve different requests without gradient communication. The router must account for uneven prompt lengths, output lengths and cached prefixes.

[Independent data shards on model replicas](https://pic3.zhimg.com/v2-b447569960a30348c83cc52dc5b4af78_b.webp)

## Tensor parallelism in the MLP

The [Megatron-LM design](https://arxiv.org/abs/1909.08053), Section 3, pairs two complementary partitions. Write a two-projection MLP as $Y=\phi(XA)B$. For $X$ of shape $[b,s,h]$, let the intermediate width be $4h$.

![Column-parallel and row-parallel projections](/media/posts/llm-infra/Attachments/Megatronv1.png)

Partition $A$ by columns and $B$ by matching rows. Rank $i$ computes $Z_i=\phi(XA_i)$ locally, with shape $[b,s,4h/p]$ on $p$ ranks. The elementwise activation works independently on each slice. The second projection produces partial sums.

```math
Y=\sum_{i=1}^p Z_iB_i.
```

An all-reduce gives every rank the full output. Splitting the first product along its reduction dimension instead would require combining partial sums before applying the nonlinearity.

## Attention heads

Partition the columns of $W_Q,W_K,W_V$ by head. Each rank can evaluate attention for its own heads. Split the output projection by the corresponding input rows and sum the partial results as in the MLP. With grouped-query attention the layout must also handle shared KV heads.

![Communication boundaries in a tensor-parallel Transformer layer](/media/posts/llm-infra/Attachments/CommunicationOperationsInTransformerLayer.png)

The basic replicated-output layout uses one forward reduction after attention and one after the MLP. Its frequent collectives favor a fast local interconnect.

## Two meanings of sequence parallelism

In [Megatron sequence parallelism](https://arxiv.org/abs/2205.05198v1), Section 4, ranks keep different token slices for operations such as layer normalization and dropout. Replace an all-reduce with a reduce-scatter, run tokenwise work on the shard and all-gather where tensor-parallel computation needs the full sequence again.

![Sequence shards between tensor-parallel operations](/media/posts/llm-infra/Attachments/TPPlusSPImplementation.png)

![Where all-gather and reduce-scatter enter the computation](/media/posts/llm-infra/Attachments/TPPlusSPImplementation1.png)

For attention itself, [Ulysses](/blog/llm-infra/parallel/deepspeed-ulysses/) exchanges token shards for head shards. [Ring Attention](/blog/llm-infra/parallel/ring-attention/) keeps local queries and circulates KV blocks. These layouts solve a different memory problem from sharding the activations outside attention.

## Layers, experts and device counts

[Pipeline parallelism](/blog/llm-infra/parallel/pipeline-parallel/) places consecutive layers on successive stages and passes activations between them. Expert parallelism places different FFNs on different ranks and routes tokens to them, often through all-to-all communication.

For independent DP, TP and PP groups, the device count is $D\times T\times P$. With two replicas, four tensor ranks and two pipeline stages this gives 16 devices. Sequence parallelism over the same four tensor ranks adds no new factor. Count only independent group dimensions.

I first check whether weights, cache and temporary activations fit. Then I compare TP within a fast node, PP across nodes and extra replicas for request throughput. During training, [state sharding](/blog/llm-infra/parallel/zero/) can also free memory for larger batches.

## Related reading

- [Parallel Matrix Multiplication and Communication](/blog/parallelism/gemm-parallel-optimization/)
- [Model parallelism for inference](https://zhuanlan.zhihu.com/p/2003423046342554380) (in Chinese)
- [An illustrated guide to Ulysses and Megatron TP/SP](https://zhuanlan.zhihu.com/p/5750410146) (in Chinese)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
