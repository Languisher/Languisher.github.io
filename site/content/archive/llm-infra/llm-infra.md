---
url: /blog/llm-infra/llm-infra/
title: A Study Guide to LLM Inference
content_lang: en
date: '2026-04-20T09:05:08.527Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
categories:
- ai-infra
show_toc: true
aliases:
- /posts/llm-infra/
- /en/posts/llm-infra/
pin: 99
abbrlink: llm-infra
description: I start with a single request, then ask what changes when it shares a GPU, a cache or a network with other requests.
---

I start with a single request, then ask what changes when it shares a GPU, a cache or a network with other requests.

## Follow one token

Read the [glossary](/blog/llm-infra/inference-terms-basic/), [attention equations](/blog/llm/llm-basic-1/) and [Transformer walkthrough](/posts/transformers/). Trace the shape of the residual stream, identify the positions stored at each layer and distinguish the prompt pass from a decode step.

## Distribute the model

Start with [collective operations](/blog/communication/collective-operations/) and [parallel layouts](/blog/llm-infra/parallelize-method/). Compare replicated data parallelism and DDP with [ZeRO and FSDP](/blog/llm-infra/parallel/zero/). Work through tensor-parallel projections and [pipeline stages](/blog/llm-infra/parallel/pipeline-parallel/). For long contexts, compare the head exchange in [Ulysses](/blog/llm-infra/parallel/deepspeed-ulysses/) with KV circulation in [Ring Attention](/blog/llm-infra/parallel/ring-attention/). A hybrid can use both across different device groups.

## Reduce attention traffic

Derive [online softmax](/blog/llm-infra/online-softmax/), then trace the loop order in [FlashAttention](/blog/llm-infra/attention/flash-attention-v1/) and [FlashAttention-2](/blog/llm-infra/attention/flash-attention-v2/). Later kernels revisit the balance between matrix operations, memory copies and scalar work. [Flash-Decoding](/blog/llm-infra/attention/flash-decoding/) addresses short query lengths. Sparse, sliding-window and linear attention change the computation or its domain.

## Manage memory and scheduling

Follow a prompt through [paged allocation](/blog/llm-infra/kv-cache-memory/paged-attention/), [prefix reuse](/blog/llm-infra/kv-cache-memory/llm-infra-prefix-cache/), eviction and transfer. Hybrid models may need different cache layouts by layer. Compare static batching with [continuous batching](/blog/llm-infra/continuous-batching/) and [chunked prefill](/blog/llm-infra/chunked-prefill/). Measure the effect of admission limits and priorities on both short and long requests.

## Work from kernels to services

Use the [roofline model](/blog/llm-infra/roofline-model/) to estimate bandwidth and compute limits. Check launch overhead, graph replay and overlap between communication and computation. Map the router, scheduler and workers in offline and online deployments. Compare a single instance with [separate prefill and decode pools](/blog/llm-infra/pdd/distserve/).

## Account for deployment cost

For [mixtures of experts](/blog/llm/moe-basics/), follow top-k routing through all-to-all dispatch, grouped matrix multiplication, the return exchange and [expert placement](/blog/llm-infra/parallel/eplb/). For multiple tenants compare separate models with [shared low-rank adapters](/blog/llm/lora/). Weight quantization, KV quantization and distillation affect different parts of the cost. Measure quality alongside throughput.

## Related reading

- [CUDA Graph Capture and Replay](/blog/llm-infra/cuda-graph/)
