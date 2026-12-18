---
url: /blog/llm-infra/parallel/pipeline-parallel/
title: Pipeline Parallelism and the Cost of Bubbles
content_lang: en
date: '2026-05-03T22:38:37.522Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Parallelism
categories:
- llm-parallelism
- ai-infra
show_toc: true
aliases:
- /posts/pipeline-parallel/
- /en/posts/pipeline-parallel/
abbrlink: pipeline-parallel
description: Layer-wise model parallelism puts successive groups of layers on different devices.
---

Layer-wise model parallelism puts successive groups of layers on different devices. Activations travel forward between stages. In training, gradients with respect to those activations travel back.

![Partitioning a model at layer boundaries](/media/posts/llm-infra/parallel/Attachments/paral_layerwise.png)

If a single batch goes through all stages before the next one starts, only one of $p$ equal stages is busy at a time. Each device spends about $1/p$ of the time computing.

![Idle devices during a single batch](/media/posts/llm-infra/parallel/Attachments/paral_layerwise_problem.png)

## Fill the pipeline with microbatches

Split a batch into $m$ microbatches. As soon as stage 1 hands off one microbatch, it can start the next. In synchronous training, accumulate the gradients and update the parameters after the batch finishes.

![Different stages work on different microbatches](/media/posts/llm-infra/parallel/Attachments/paral_pp.png)

![Filling, running and draining the pipeline](/media/posts/llm-infra/parallel/Attachments/paral_pipeline_batch.png)

With equal stage times and negligible communication, the forward pipeline takes $m+p-1$ slots. The ratio of idle time to useful time per stage is

```math

\frac{n_{\text{stages}} - 1}{n_{\text{micro-batches}}}
```

The fraction of total time idle is $(p-1)/(m+p-1)$. For four stages and eight microbatches, these are $3/8$ and $3/11$ respectively. More microbatches reduce the relative fill and drain time, but tiny matrix products can lose efficiency. An uneven split also leaves the entire pipeline waiting on the slowest stage.

## Moving weight gradients into idle slots

For an elementwise activation,

```math

y = \sigma(z), \qquad z = W x
```

Given the incoming gradient, the layer computes

```math
g_z=g_y\odot\sigma'(z),\qquad g_x=W^\top g_z,\qquad
g_W=g_z x^\top.
```

![The two branches of the backward dependency graph](/media/posts/llm-infra/parallel/Attachments/paral_computegraph.png)

The preceding stage needs $g_x$ immediately to continue backpropagation. The optimizer needs $g_W$ later. [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241), Section 2, exploits this separation by scheduling some weight-gradient computations in otherwise idle slots.

![A schedule with separate input-gradient and weight-gradient work](/media/posts/llm-infra/parallel/Attachments/paral_pp_zerobubble.png)

Deferral keeps inputs and intermediate gradients alive longer. A feasible schedule has to respect that memory budget, the optimizer deadline and the execution times of all three kinds of work. Autoregressive inference has no backward pass to move into these gaps.
