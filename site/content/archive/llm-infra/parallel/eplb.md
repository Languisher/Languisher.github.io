---
url: /blog/llm-infra/parallel/eplb/
title: Balancing Experts Across GPUs
content_lang: en
date: '2026-05-04T07:38:34.699Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-MoE
categories:
- llm-parallelism
- ai-infra
show_toc: true
aliases:
- /posts/eplb/
- /en/posts/eplb/
abbrlink: eplb
description: A router assigns tokens to logical experts.
---

A router assigns tokens to logical experts. The serving system decides where those experts live. Even a perfectly even split of expert **counts** can give two GPUs very different amounts of work.

## Rearranging experts

Suppose four experts receive 25%, 50%, 20% and 5% of all assignments.

| Layout | Rank 0 | Rank 1 | Busiest rank |
|---|---|---|---:|
| Original | E0 + E1 | E2 + E3 | 75% |
| Swap E1 and E2 | E0 + E2 | E1 + E3 | 55% |

The second layout reduces the longest queue if the experts cost the same per token. During all-to-all dispatch and combine, a busy destination can also delay its peers. A topology-aware placement may keep more transfers on the same node. Balancing assignment counts alone gives no such guarantee.

## Replicating a hot expert

With an extra physical slot, copy E1 and split its traffic. Two replicas now receive about 25% each if routing divides the load evenly. The model still selects E1 once for a given assignment. The dispatcher picks one copy. Extra memory and moving weights are real costs, particularly when the popularity of experts changes quickly.

## Reading the placement code

![Measuring demand, planning a placement and deploying it](/media/posts/llm-infra/parallel/Attachments/EPLB.png)

In the [DeepSeek EPLB implementation](https://github.com/deepseek-ai/EPLB/blob/main/eplb.py), start with one row of historical assignment counts per MoE layer.

- `balanced_packing` processes large weights first and assigns each to a lightly loaded pack with a free slot. The capacity constraint prevents one GPU from accumulating too many small experts.
- `replicate_experts` starts every logical expert with one copy. For each spare slot it chooses the largest estimated load per copy. It records the logical ID, the new replica's ordinal and the updated copy count.
- `rebalance_experts_hierarchical` accounts for groups and nodes before placing physical copies on GPUs. A physical-to-logical map identifies the weights to install. The reverse mapping lets dispatch choose among replicas.

Here is the replica-count step for a single layer.

```python
def replica_counts(load, physical_slots):
    if not load or physical_slots < len(load):
        raise ValueError("Each logical expert needs a slot")
    copies = [1] * len(load)
    for _ in range(physical_slots - len(load)):
        hot = max(range(len(load)), key=lambda i: load[i] / copies[i])
        copies[hot] += 1
    return copies

assert replica_counts([25, 50, 20, 5], 5) == [1, 2, 1, 1]
```

Measure, plan and install on different time scales. A practical executor can prepare new copies while the old mapping remains active, then switch the routing tables once the weights are ready. Compare the reduction in peak rank time with the cost of each migration.
