---
url: /blog/llm-infra/kv-cache-memory/paged-attention/
title: How PagedAttention Allocates the KV Cache
content_lang: en
date: '2026-05-03T22:51:43.774Z'
author: Nan Lin
draft: false
tags:
- LLM-KVCache
categories:
- kvcache-optimization
- ai-infra
show_toc: true
aliases:
- /posts/paged-attention/
- /en/posts/paged-attention/
abbrlink: paged-attention
description: At admission time a server knows the prompt length but rarely knows how long the answer will be.
---

At admission time a server knows the prompt length but rarely knows how long the answer will be. Reserving one contiguous region for every possible output token can leave memory reserved for tokens that are never generated.

## A block table for each request

[PagedAttention, v1](https://arxiv.org/abs/2309.06180v1), Section 4, divides the cache into equal-sized physical blocks. The positions within a sequence remain logically consecutive. Each request owns a table mapping logical block numbers to physical blocks in a shared pool.

![Several consecutive token positions fit in one KV block](/media/posts/llm-infra/kv-cache-memory/Attachments/KVCacheBlock.png)

![A request's logical blocks point to physical blocks in the pool](/media/posts/llm-infra/kv-cache-memory/Attachments/PagedAttention.png)

Take a block size of four and a table `[7, 2, 9]`. For logical position $t$, compute `block, offset = divmod(t, 4)` and look up `table[block]`.

| Position | Logical block | Physical block | Offset |
|---:|---:|---:|---:|
| 0 | 0 | 7 | 0 |
| 5 | 1 | 2 | 1 |
| 9 | 2 | 9 | 1 |

A ten-token sequence has two spare positions. Tokens 10 and 11 fill them. Token 12 requires one more block, which can come from anywhere in the pool. The attention kernel must stop at the current sequence length so it never attends to unused slots.

## Fragmentation and sharing

Fixed-size allocation avoids the need to find a contiguous hole spanning the whole request. For a single unshared sequence the last block can still waste up to $B-1$ slots. Smaller blocks reduce this waste but require more table entries and lookups.

Suppose two samples branch after token 9. Both can reference blocks 7 and 2. If they also share block 9, the first writer must obtain a private copy of its two valid entries before appending. The other branch can keep the old block once it has exclusive ownership. A reference count tells the allocator when it can reclaim each block. This copy-on-write scheme also applies to beam search.
