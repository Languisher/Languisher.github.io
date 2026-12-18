---
url: /blog/communication/collective-operations/
title: Collective Operations and the Cost of Ring AllReduce
content_lang: en
date: '2026-03-10T08:51:38.942Z'
author: Nan Lin
draft: false
tags:
- Collective Communication
- Communication
categories:
- communication
- ai-infra
show_toc: true
aliases:
- /posts/collective-communication/
- /en/posts/collective-communication/
lastmod: '2026-05-06T06:01:13.000Z'
abbrlink: collective-communication
---

Suppose $p$ ranks each start with an $N$-byte vector. A sum AllReduce produces the elementwise sum at every rank. Each rank starts and ends with a complete vector, even though a ring algorithm transfers smaller pieces at each step.

![The input and output layouts distinguish the collective operations.](/media/posts/communication/Attachments/collective_communication.png)

## Where the data ends up

| Operation | Input | Result |
| --- | --- | --- |
| Broadcast | One root buffer | A copy on each rank |
| Gather | One contribution per rank | Rank-ordered concatenation at the root |
| AllGather | One contribution per rank | The full concatenation everywhere |
| Reduce | Equal-shaped inputs | Elementwise reduction at the root |
| AllReduce | Equal-shaped inputs | The reduction everywhere |
| ReduceScatter | Full inputs split into chunks | One reduced chunk per rank |
| AllToAll | A block for each destination | One addressed block from each source |

Gather preserves each input. Reduce combines corresponding positions using an operator such as sum or maximum. Reducing the vectors $[1,2]$ and $[3,4]$ by sum produces $[4,6]$, while gathering them produces $[1,2,3,4]$.

## Circulate chunks around a ring

Number four ranks from 0 to 3. Each sends to its successor modulo four and receives from its predecessor. In AllGather, start with chunk $i$ at rank $i$. Forward the most recently received chunk on the next step.

| Step | Rank 0 gains | Rank 1 gains | Rank 2 gains | Rank 3 gains |
| --- | --- | --- | --- | --- |
| 1 | 3 | 0 | 1 | 2 |
| 2 | 2 | 3 | 0 | 1 |
| 3 | 1 | 2 | 3 | 0 |

Place each chunk in its final slot by source rank. The receive order at one rank can differ from the final buffer order.

## ReduceScatter followed by AllGather

Divide each full vector into $p$ equal chunks. During ReduceScatter, each rank receives a partial sum, adds its own contribution for that chunk, and forwards it. After $p-1$ steps each rank owns one completed reduction. AllGather distributes those completed chunks in another $p-1$ steps.

![The first phase accumulates contributions. The second circulates the results.](/media/posts/communication/Attachments/all_reduce.png)

Each phase sends $N/p$ bytes per step per rank. Thus the outgoing volume per rank is

$$
V_{\rm send}=2(p-1)N/p.
$$

A rank receives the same volume. Counting every transmitted byte once across the network gives $2(p-1)N$. For four ranks and a 100 MB tensor, each rank sends 150 MB and receives 150 MB. The often quoted $2N$ is the large-$p$ limit of **one rank's outgoing traffic**.

If one step costs startup time $\alpha$ plus transfer time at bandwidth $B$, an idealized estimate is $2(p-1)\alpha+2(p-1)N/(pB)$. This omits reduction cost and contention. A tree can reduce startup depth for small messages. For the scheduling implications, see [Collective Communication](/blog/communication/collective-communication/) and the [NCCL operation definitions](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html).
