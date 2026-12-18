---
url: /blog/communication/gpu-topology/
title: Reading a GPU Topology Matrix
content_lang: en
date: '2026-05-27T08:19:09.449Z'
author: Nan Lin
draft: false
tags:
- GPU
- Communication
categories:
- communication
- ai-infra
show_toc: true
aliases:
- /posts/gpu-topology/
- /en/posts/gpu-topology/
abbrlink: gpu-topology
description: A topology matrix helps explain why two GPUs exchange tensors efficiently yet reach the same network adapter through very different paths.
---

A topology matrix helps explain why two GPUs exchange tensors efficiently yet reach the same network adapter through very different paths. On an NVIDIA host, start with the [topology command](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

```bash
nvidia-smi topo -m
```

![GPU, NIC, and CPU affinity on the eight-GPU machine in this example.](/media/posts/communication/Attachments/nvidia-smi-topo-output.png)

## Decode the legend

| Entry | Path |
| --- | --- |
| X | The same device |
| PIX | At most one PCIe bridge |
| PXB | Multiple PCIe bridges without crossing a host bridge |
| PHB | A PCIe host bridge |
| NODE | Different host bridges within one NUMA node |
| SYS | A path across the system interconnect between NUMA nodes |
| NV followed by a number | A bonded set of NVLinks |

## Read the GPU rows first

Here GPU0 through GPU3 are close to NUMA node 0, and GPU4 through GPU7 to node 1. The GPU pairs show `NV18`. This indicates NVLink connectivity across the group. A switch can provide that connectivity, so the matrix alone does not establish a dedicated physical bundle between every pair.

![CPU sockets, local memory, and PCIe devices form separate locality domains.](/media/posts/communication/Attachments/NUMA.png)

For tensor and expert parallelism, check GPU peer bandwidth first. A cross-socket pair can still exchange GPU data over NVLink. CPU affinity matters for host buffers, input processing, and paths through PCIe.

## Then check network affinity
```
GPU0 -> NIC1 = PIX
GPU0 -> NIC0 = NODE
GPU0 -> NIC3 = SYS
```

GPU0 reaches NIC1 through a short PCIe path. NIC0 crosses host bridges and NIC3 crosses NUMA nodes. The example suggests trying NIC1 for GPUs 0 and 1, NIC2 for 2 and 3, NIC3 for 4 and 5, and NIC4 for 6 and 7.

These are candidate pairings. Actual throughput also depends on link width, peer access support, contention, and routing. Measure simultaneous transfers at the intended message sizes before hard-coding an affinity policy.

## Related reading

- [GPU Interconnects Within and Across Servers](/blog/communication/ai-server-communication-basic/)
