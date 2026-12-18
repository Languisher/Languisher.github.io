---
url: /blog/communication/collective-communication/
content_lang: en
title: Collective Communication
subtitle: How GPU ranks exchange data in a mixture-of-experts layer
aliases:
  - /blog/communication/集体通信/
date: 2026-10-27
author:
  - Nan Lin
  - Codex
draft: false
description: "How collective operations distribute results, how NCCL implements exchanges, and why the fastest dispatch can leave an MoE layer waiting."
categories: []
tags:
  - Communication
show_toc: true
weight: 0
---

## What does each rank receive?

A **collective** describes a data operation across a group of participants. A **rank** is a participant's index within that group. In a GPU communicator, each rank identifies a participating device. One process can manage several devices.

Suppose four ranks hold the numbers 1, 2, 3, and 4 in rank order. A sum AllReduce gives every rank 10. An AllGather gives every rank the ordered list $[1,2,3,4]$. The inputs are identical across the two examples. The operation determines what information survives.

![Four ranks perform AllReduce, AllGather, ReduceScatter, and AllToAll. Colors identify ranks.](Attachments/Collective%20Communication.svg)

| Operation | What the participants receive |
| --- | --- |
| Broadcast | Every rank gets a copy of the root rank's buffer. |
| Reduce | The root gets the elementwise reduction of all input buffers. |
| AllReduce | Every rank gets the complete reduction. |
| AllGather | Every rank gets all contributions in rank order. |
| ReduceScatter | Each rank gets its assigned slice of the elementwise reduction. |
| AllToAll | Each rank gets the block addressed to it from each source, including itself. |

In the bottom-left panel, each letter identifies a position in the input buffer. For a sum ReduceScatter, the first rank receives the sum of all the A entries. The other ranks receive the respective sums for B, C, and D. Following this operation with an AllGather reconstructs the complete AllReduce result on every rank.

## Semantics, algorithms, and schedules

**Semantics** specify the required result. For a sum AllReduce, every rank must receive the sum at each position. An **algorithm** describes how ranks produce that result. A **schedule** specifies which chunks move over which links, when each transfer can start, and which transfers can overlap.

For example, one schedule can start forwarding the first reduced chunk while another chunk is still being computed. A schedule search can also start with the required outputs, the available links, and the dependencies between chunks. This allows it to consider paths beyond a single ring or tree. The reduction order can affect rounding in floating-point arithmetic.

### Ring, tree, and hierarchical algorithms

- A **ring** orders the ranks in a cycle. In a common implementation of AllReduce, each rank forwards chunks to its neighbor during ReduceScatter, then circulates the reduced chunks during AllGather. With $p$ ranks and equal chunks, each phase takes $p-1$ rounds.
- A **tree** combines partial results on the way to a root and broadcasts the result back down. A balanced binary tree has logarithmic depth. Its internal ranks handle several transfers.
- A **hierarchical algorithm** exploits differences between links. For example, GPUs can first reduce data within each node, exchange partial results across nodes, and distribute the result locally.

Round counts alone cannot predict elapsed time. Message size, link bandwidth, and concurrent traffic affect how long each round takes.

### NVIDIA NCCL

NVIDIA's [NCCL collective operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) expose the result the caller wants. For example, ranks that call `ncclAllReduce` must agree on the element count, data type, and reduction operation. The application specifies a [CUDA stream](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html). The receiving buffer is ready for use once the operation completes on that stream.

In a fixed-count AllToAll, each source sends the same number of elements to each destination. [MPI_Alltoallv](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Alltoallv.3.html) allows counts and buffer offsets to vary by peer. The sender and receiver still need to agree on each transfer. NCCL applications can express variable-size exchanges with [grouped point-to-point calls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html). Each `ncclSend` must match a corresponding `ncclRecv` with the same count and type.

## Where collectives enter a model

Data-parallel training often reduces gradients across replicas. Tensor-parallel layers can sum partial matrix products, and context-parallel attention can exchange key and value blocks. Expert parallelism adds a complication. The routing decisions for the current batch determine how much data each peer needs.

### Expert parallelism

In a mixture-of-experts (MoE) layer, different GPUs host different experts. A typical [all-to-all token dispatcher](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/token_dispatcher.py) handles two exchanges around the expert computation.

1. **Dispatch** groups token representations by their selected experts and sends them to the GPUs hosting those experts.
2. **Expert computation** runs the local experts' matrix multiplications and nonlinearities on their assigned tokens.
3. **Combine** returns the outputs to the originating ranks and restores token order. When a token uses several experts, the layer combines their contributions with routing weights.

If a rank routes six tokens to one peer and two to another, an unpadded exchange can send six and two representations, respectively. Padding both transfers to six sends four extra slots. The actual traffic depends on the implementation, even for the same routing decisions.

### When does the last expert finish?

We can optimize for the time when dispatch ends or for the time when the layer finishes. Consider a sender with one outgoing link and two transfers. Each takes 1 ms. Expert A needs 5 ms of computation and expert B needs 1 ms. They run on different GPUs, and each can start as soon as its input arrives.

| Dispatch order | Dispatch ends | A finishes | B finishes | Both outputs ready |
| --- | --- | --- | --- | --- |
| A first | 2 ms | 6 ms | 3 ms | 6 ms |
| B first | 2 ms | 7 ms | 2 ms | 7 ms |

Both schedules finish dispatch at the same time. Sending A's input first saves 1 ms before the combine phase. This example assumes that transfers overlap with computation and that combine waits for both outputs. A barrier before expert computation would erase the gain. To evaluate a real schedule, measure when experts can start and when the layer finishes, including combine.
