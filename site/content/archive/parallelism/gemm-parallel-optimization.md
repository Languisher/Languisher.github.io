---
url: /blog/parallelism/gemm-parallel-optimization/
title: Parallel Matrix Multiplication and Communication
content_lang: en
date: '2026-04-17T07:15:09.748Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Mathematics
- Parallelism
categories:
- ai-infra
show_toc: true
aliases:
- /posts/gemm-parallel-optimization/
- /en/posts/gemm-parallel-optimization/
abbrlink: gemm-parallel-optimization
description: Which dimension you partition determines whether the workers compute different outputs or different contributions to the same output.
---

Which dimension you partition determines whether the workers compute different outputs or different contributions to the same output. Consider $C=AB$ with $A\in\mathbb R^{M\times N}$ and $B\in\mathbb R^{N\times K}$.

```math
\forall (i, k) \in [\![1, M]\!] \times [\![1, K]\!], \quad C_{ik} = \sum_{j=1}^N A_{ij}B_{jk}
```

## Splitting a free dimension

Partition B by columns and replicate A. Rank $p$ computes $AB_p$, a complete set of output columns. Similarly, splitting A by rows and replicating B gives complete output rows. No reduction is needed if the inputs already have those layouts. Use AllGather when every rank needs the full output.

![Row and column partitions produce disjoint output blocks. An inner partition produces partial sums.](/media/posts/parallelism/Attachments/GEMMOptimization.png)

## Splitting the contraction

Assign disjoint blocks of the shared dimension $N$ to workers. Each worker holds the corresponding columns of A and rows of B.

```math
C_{ik}^{(p)} = \sum_{j \in J_{p} }A_{ij }B_{jk},\quad C_{ik} = \sum_{p}C_{ik}^{(p)}
```

The partial matrices have the same shape. Their entries must be added. AllReduce returns the entire result everywhere, while ReduceScatter leaves each worker with a reduced shard.

## A local NumPy check

The simulation below uses four column partitions. Concatenation represents the layout after gathering the pieces.

```python
# Code for (a)
import numpy as np
M, N, K = 4, 16, 8

A = np.random.randint(0, 10, size=(M, N))
B = np.random.randint(0, 10, size=(N, K))
print("Matrix A shape:", A.shape)
print("Matrix B shape:", B.shape)

num_splits = 4
assert K % num_splits == 0, "K must be divisible by num_splits"
B_splits = np.split(B, num_splits, axis=1)
for i, B_split in enumerate(B_splits):
    print(f"Split {i} shape: {B_split.shape}")

# Distributed computation of A @ B using splits of B
local_results = [A @ B_split for B_split in B_splits]
for i, local_result in enumerate(local_results):
    print(f"Local result {i} shape: {local_result.shape}")

# Assemble the final result: AllGather
C_final = np.hstack(local_results)
# equivalent to C_final = np.concatenate(local_results, axis=1)
print("Final result shape:", C_final.shape)
```

```python
np.testing.assert_array_equal(C_final, A @ B)
partial = [a @ b for a, b in zip(np.split(A, 4, axis=1),
                                 np.split(B, 4, axis=0))]
np.testing.assert_array_equal(sum(partial), A @ B)
```

## Three matrices

```math
(A,B,C) \mapsto ABC, \quad A \in \mathbb{R}^{M \times N}, \; B \in \mathbb{R}^{N \times K}, \; C \in \mathbb{R}^{K \times L}
```

Partition B by columns and C by the matching rows. The intermediate $AB_p$ can flow straight into $(AB_p)C_p$. Sum these partial products once at the end. An elementwise activation can also run locally between the products. An operation that mixes the partitioned channels may require communication earlier.

![Matching the two layouts avoids gathering the intermediate matrix.](/media/posts/parallelism/Attachments/3MGEMMOptimization.png)
