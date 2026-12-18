---
url: /blog/llm-infra/cuda-graph/
title: CUDA Graph Capture and Replay
content_lang: en
date: '2026-05-14T16:14:50.003Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
categories:
- ai-infra
show_toc: true
aliases:
- /posts/cuda-graph/
- /en/posts/cuda-graph/
lastmod: '2026-05-15T10:16:52.000Z'
abbrlink: cuda-graph
description: A CPU that launches many short kernels can leave gaps between GPU operations.
---

A CPU that launches many short kernels can leave gaps between GPU operations. A CUDA graph records operations and their dependencies, instantiates an executable graph, and lets the host submit the graph again with one launch. Capturing several kernels does not fuse their arithmetic into one kernel.

![Replaying a graph reduces repeated host submission work.](/media/posts/llm-infra/Attachments/CUDAGraphs.png)

## Capture in PyTorch

Warm up the workload on a side stream before capture. Keep the input, output, and parameter storage alive. A replay uses the recorded addresses, so copy new data into the existing input buffer. Rebinding a Python variable to a different tensor cannot update an address already captured.

![Stable input and output buffers connect the graph to changing requests.](/media/posts/llm-infra/Attachments/CUDAGraph.png)

```python
import torch

x = torch.zeros(16, 128, device="cuda")
w = torch.randn(128, 128, device="cuda")
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(3):
        y = x @ w
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    y = x @ w

x.copy_(torch.randn_like(x))
graph.replay()
result = y.clone()
torch.testing.assert_close(result, x @ w)
```

The clone keeps a result beyond the next replay. During training, the captured segment can also include compatible backward and optimizer operations. CPU decisions and host synchronization inside capture require special care.

## Serving variable batches

A server can capture several batch sizes and pad requests to the next available size. Update token IDs, positions, and KV block tables in the recorded buffers before replay. Mask inactive slots, ignore padded outputs, and fall back to eager execution when a workload falls outside the captured shapes. Budget the memory retained by each capture.

The accompanying notebook illustrates training, inference, and multiple batch sizes.

## Related reading

- [CUDA-Graph-Example.ipynb](/media/posts/llm-infra/Attachments/CUDA-Graph-Example.ipynb)
- [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)
