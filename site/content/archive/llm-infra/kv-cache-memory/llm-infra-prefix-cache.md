---
url: /blog/llm-infra/kv-cache-memory/llm-infra-prefix-cache/
title: Prefix Caching in vLLM
content_lang: en
date: '2026-04-11T09:21:04.373Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-KVCache
categories:
- kvcache-optimization
- ai-infra
show_toc: true
aliases:
- /posts/llm-infra-prefix-cache/
- /en/posts/llm-infra-prefix-cache/
abbrlink: llm-infra-prefix-cache
description: A shared system prompt can account for much of the prefill work in a chat service.
---

A shared system prompt can account for much of the prefill work in a chat service. Reusing its keys and values saves computation and allows concurrent requests to share storage.

## Why the whole prefix matters

In the illustration, request 2 shares the first token of request 1, while request 3 shares the first two. Requests 2 and 3 have identical tokens at positions 5–7, but their earlier histories differ. The contextual representations at those positions can therefore differ too.

![A matching suffix after a divergence cannot generally reuse the cached states](/media/posts/llm-infra/kv-cache-memory/Attachments/PrefixCache.png)

This token-level example explains the semantics. A block-based implementation normally reuses only complete blocks. The lookup key combines the parent block hash, the exact token IDs in this block and any extra identity needed for correctness or isolation, such as an adapter ID, multimodal input hash or cache salt.

## Following a hit through the V1 block pool

![Request tables, the prefix index and the free block queue](/media/posts/llm-infra/kv-cache-memory/Attachments/vLLMv1KVCacheManager.png)

The [vLLM V1 design](https://docs.vllm.ai/en/stable/design/prefix_caching/) separates three jobs. The request table records the blocks a sequence uses, the hash index finds cached content, and the pool tracks blocks available for allocation.

1. Look up full blocks in order and stop at the first miss. Check capacity for the new work, accounting for the matched blocks that will leave the free queue.
2. Pin each hit. A positive reference count means the block is already in use. A zero count can mean its contents are still cached and it sits on the free queue. Remove such a block from that queue before reusing it.
3. Allocate blocks for the suffix. When recycling a cached block, remove its old index entry. Index new complete blocks as they become eligible for reuse.
4. Release references when a request finishes. A block whose count reaches zero can remain indexed until the allocator needs the space.

A hit saves the matched prefill computation. New queries must still attend to the prefix. Hashing, lookup, eviction and any final computation needed to obtain logits also cost time. Report the number of tokens reused alongside the request hit rate.

## Related reading

- [Prefix caching in vLLM](https://zhuanlan.zhihu.com/p/1896927732027335111) (in Chinese)
