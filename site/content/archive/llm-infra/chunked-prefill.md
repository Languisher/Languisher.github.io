---
url: /blog/llm-infra/chunked-prefill/
title: Chunked Prefill
content_lang: en
date: '2026-04-19T10:14:35.442Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Parallelism
categories:
- ai-infra
show_toc: true
aliases:
- /posts/chunked-prefill/
- /en/posts/chunked-prefill/
abbrlink: chunked-prefill
description: A long prompt can monopolize a serving iteration.
---

A long prompt can monopolize a serving iteration. Chunked prefill gives the scheduler a chance to run other requests before it reaches the end of that prompt.

## One chunk at a time

A prompt of $S$ tokens takes $\lceil S/c\rceil$ chunks at a fixed chunk size $c$. The final chunk can be shorter.

![Splitting the input along the sequence dimension](/media/posts/llm-infra/Attachments/ChunkedPrefill.png)

![How the KV cache grows between chunks](/media/posts/llm-infra/Attachments/ChunkedPrefillWorkflow.png)

Suppose the engine has already processed $p$ tokens. At each layer it projects the next $r\le c$ tokens into queries, keys and values, then appends the new keys and values to the cache. Local query $i$ can see keys $0$ through $p+i$, inclusive. The mask is triangular over the new keys and fully open over the preceding prefix. The logits at the last prompt position let the sampler choose the first output token.

For a ten-token prompt and $c=4$, the three chunks contribute $10$, $26$ and $19$ visible query–key pairs. Their sum is still $10\cdot11/2$. Chunking limits temporary activations and can reduce peak workspace. Full-context causal attention still does quadratic work, and the final prompt cache still holds ten positions.

## Sharing an iteration with decode

![Interleaving prompt chunks and decoding requests](/media/posts/llm-infra/Attachments/ChunkedPrefillProcess.png)

A larger chunk amortizes launch and weight-loading costs. A smaller one shortens the wait for the next decode step but can increase time to first token. Tune the size against the distribution of input lengths and the gap users can tolerate between tokens.

[SARATHI, v1](https://arxiv.org/abs/2308.16369v1), Sections 3–4, uses a prefill chunk to keep the matrix multiplications efficient and fills out the batch with decodes. More uniform batches also help keep pipeline stages busy. A decode-first scheduler can instead reserve space for active streams and spend the remaining token budget on prompts.

## Related reading

- [Streamlining AI Inference Performance and Deployment with NVIDIA TensorRT-LLM Chunked Prefill](https://developer.nvidia.com/blog/streamlining-ai-inference-performance-and-deployment-with-nvidia-tensorrt-llm-chunked-prefill/)
