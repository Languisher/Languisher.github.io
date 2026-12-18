---
url: /blog/llm-infra/continuous-batching/
title: Continuous Batching
content_lang: en
date: '2026-05-01T17:29:43.639Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
categories:
- ai-infra
show_toc: true
aliases:
- /posts/continuous-batching/
- /en/posts/continuous-batching/
lastmod: '2026-05-04T21:46:45.000Z'
abbrlink: continuous-batching
description: An online server can reconsider batch membership after every model step.
---

An online server can reconsider batch membership after every model step. If one request reaches its stop token, another can use the available capacity on the next step.

## Where a fixed batch wastes work

A rectangular batch pads shorter prompts. Unless the implementation skips padding, those positions consume compute. A second problem appears during generation. Even if finished answers stream back immediately, their slots may stay idle until the longest answer finishes.

![Padding and empty slots in a static batch](/media/posts/llm-infra/Attachments/NaiveBatching.png)

![Reassigning a slot as soon as a request finishes](/media/posts/llm-infra/Attachments/ContinuousBatchingGoal.png)

Continuous batching controls **when** requests run. Ragged batching controls **how** their tokens are laid out. These techniques work well together, but each solves a different problem.

## Packing three prompts

A block-diagonal causal mask isolates requests and hides future positions within each request.

![The diagonal blocks correspond to individual prompts](/media/posts/llm-infra/Attachments/RaggedBatching.png)
```
A = [a0, a1, a2, a3]   global index: 0,1,2,3
B = [b0, b1]           global index: 4,5
C = [c0, c1, c2]       global index: 6,7,8
```

After packing, the model sees nine positions.
```
tokens = [a0,a1,a2,a3,b0,b1,c0,c1,c2]
```

Record the starting offset and length of each request.
```
seq_start_loc = [0, 4, 6];
seq_len       = [4, 2, 3];
```

We can recover the legal key range without allocating a dense nine-by-nine mask. Here is the boundary calculation for pure prefill, with one conceptual worker per query.

```cpp
int q_idx = global_query_index;

int req_id = find_request(q_idx, seq_start_loc);

int start = seq_start_loc[req_id];
int local_pos = q_idx - start;

// request boundary + causal boundary
int kv_begin = start;
int kv_end = start + local_pos + 1;

for (int j = kv_begin; j < kv_end; ++j) {
    score = dot(Q[q_idx], K[j]);
    // softmax accumulate V[j]
}
```

![Global offsets and positions relative to a request](/media/posts/llm-infra/Attachments/ContinuousBatchingIllustrate.png)

## Following a mixed batch through vLLM V1

The scheduler decides how many tokens each request gets. The model runner prepares the packed inputs and the [attention backend metadata](https://docs.vllm.ai/en/stable/api/vllm/v1/attention/backend/). A backend can assign whole query tiles to a request, avoiding a per-token search for its owner.

Take the same query lengths and give B six cached positions and C four. The cumulative array `query_start_loc = [0, 4, 6, 9]` includes a sentinel so adjacent entries give the query length. For this step, `seq_lens = [4, 8, 7]` includes both cached and new positions.

| Request | Packed queries | Cached positions | Last key visible to each query |
|---|---|---:|---|
| A | 0–3 | 0 | 0, 1, 2, 3 |
| B | 4–5 | 6 | 6, 7 |
| C | 6–8 | 4 | 4, 5, 6 |

The second query of C has packed index 7, local index 1 and logical position 5. With four tokens per block, it can read through offset 1 of C's second physical block. The following pseudocode assumes ordinary full causal attention.

```cpp
int req_id = blockIdx.x;

int q_start = query_start_loc[req_id];
int q_end   = query_start_loc[req_id + 1];
int q_len   = q_end - q_start;

int seq_len = seq_lens[req_id];

int context_len = seq_len - q_len;

int local_q = get_local_q_pos_inside_request();

int max_kv_pos = context_len + local_q;

for (int kv_pos = 0; kv_pos <= max_kv_pos; ++kv_pos) {

    int logical_block = kv_pos / BLOCK_SIZE;
    int block_offset  = kv_pos % BLOCK_SIZE;

    int physical_block = block_table[req_id][logical_block];

    K = k_cache[physical_block][block_offset];
    V = v_cache[physical_block][block_offset];
}
```

The block table translates logical positions for reads. The slot mapping tells the cache writer where to put new keys and values. With a one-token decode, the query sees the entire prefix and its own position. Sliding windows impose an additional lower bound.

## Adding chunked prefill

![Serving three requests under a per-step token budget](/media/posts/llm-infra/Attachments/ContinuousBatching.png)

For example, reserve one token for each of three active decodes in a 16-token iteration. Up to 13 positions remain for prompt chunks, subject to available cache blocks. Retire completed streams, keep unfinished ones and admit more work as space permits. Larger blocks reduce bookkeeping but can leave more unused slots at the end of a sequence.
