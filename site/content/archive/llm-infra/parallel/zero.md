---
url: /blog/llm-infra/parallel/zero/
title: How ZeRO and FSDP Shard Training State
content_lang: en
date: '2026-05-03T20:40:00.127Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Parallelism
categories:
- ai-infra
show_toc: true
aliases:
- /posts/zero/
- /en/posts/zero/
abbrlink: zero
description: Replicated data parallelism stores the same parameters, gradients and optimizer state on each rank.
---

Replicated data parallelism stores the same parameters, gradients and optimizer state on each rank. Sharding changes who owns each state and when another rank needs to see it.

## One training step

With a global batch of $B$ examples and a mean loss, an SGD step is

```math
\theta_{t+1}=\theta_t-\frac{\eta}{B}\sum_{i=1}^{B}\nabla_\theta f(\theta_t;x_i).
```

Each rank runs a forward pass on its own examples, backpropagates locally and participates in a reduction. Equal local batch sizes let us average rank means. Unequal sizes require weighting by example count. Adam uses the reduced gradient to update its moments before taking the parameter step.

![Mixed-precision forward, backward and optimizer steps](/media/posts/llm-infra/parallel/Attachments/mixed_precision_training.png)

## Counting bytes

Assume two-byte weights and gradients, a four-byte master weight and two four-byte Adam moments. That gives 16 bytes per parameter. Different gradient precision or an optimizer without master weights changes the total.

For $P$ parameters and $D$ data-parallel ranks, the idealized persistent bytes per rank are

| Strategy | Two-byte weights | Two-byte gradients | Master weights and moments | Total |
|---|---:|---:|---:|---:|
| Replicated | $2P$ | $2P$ | $12P$ | $16P$ |
| ZeRO-1 | $2P$ | $2P$ | $12P/D$ | $4P+12P/D$ |
| ZeRO-2 | $2P$ | $2P/D$ | $12P/D$ | $2P+14P/D$ |
| ZeRO-3 | $2P/D$ | $2P/D$ | $12P/D$ | $16P/D$ |

![Model state partitioning in the three ZeRO stages](/media/posts/llm-infra/parallel/Attachments/Zero.png)

The table excludes activations, temporary gathers, communication buffers and allocator overhead. With a ring all-reduce of a two-byte gradient vector, each rank sends approximately $2(D-1)/D$ times the vector size and receives the same amount.

## Who performs each update?

**Stage 1** partitions optimizer state. Each owner updates its portion of the weights. An all-gather restores the full updated parameter vector on each rank.

![Owners update their shards and exchange the results](/media/posts/llm-infra/parallel/Attachments/paral_zero_1.png)

**Stage 2** also partitions gradients. Reduce-scatter combines contributions and delivers each reduced shard to its owner. Completed gradient buckets can be released sooner.

**Stage 3** also partitions parameters. A fully sharded data-parallel implementation can gather one layer group just before it runs and release the full copy afterward. If the full copy was released, backward needs another gather. FSDP and ZeRO-3 share this pattern, though their wrapping, prefetch and resharding policies can differ.

```text
prefetch(group[0])
for i in range(number_of_groups):
    wait_for_gather(group[i])
    if i + 1 < number_of_groups:
        prefetch(group[i + 1])
    forward(group[i])
    release_full_copy(group[i])
```

![Gathering one group at a time and reducing gradient shards](/media/posts/llm-infra/parallel/Attachments/paral_zero_3.png)

Ranks must issue compatible collectives in the same order. Waiting for the gathered parameters enforces a local dependency, but does not guarantee identical control flow across ranks. Larger groups amortize latency while increasing peak memory. See [ZeRO, v3](https://arxiv.org/abs/1910.02054v3), the model-state memory analysis and partitioning scheme.

## Related reading

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/pdf/1910.02054)
