---
url: /blog/communication/ai-server-communication-basic/
title: GPU Interconnects Within and Across Servers
content_lang: en
date: '2026-05-26T19:21:00.833Z'
author: Nan Lin
draft: false
tags:
- Communication
- PCIe
- NVLink
- InfiniBand
- RoCE
categories:
- communication
- ai-infra
show_toc: true
aliases:
- /posts/ai-server-communication-basic/
- /en/posts/ai-server-communication-basic/
abbrlink: ai-server-communication-basic
description: A tensor crossing a cluster may travel over several links with different bandwidths.
---

A tensor crossing a cluster may travel over several links with different bandwidths. Start by tracing the actual path between source and destination memory.

## PCI Express and peer access

The CPU connects to PCIe devices through a root complex. Switches fan out lanes to endpoints such as GPUs, network cards, and storage devices. An x16 link has sixteen lanes, each with a transmit and receive direction.

![A PCIe hierarchy links the host and its devices.](/media/posts/communication/Attachments/PCIe-Interpretation.png)

A DMA engine can move data without a CPU loop copying each element. With supported peer access, a GPU can reach peer memory through the device fabric. Otherwise a copy may stage through host memory, first from the source GPU to the host and then from the host to the destination. That adds traffic on both legs and consumes host memory bandwidth.

![Peer transfers and transfers staged through host memory follow different paths.](/media/posts/communication/Attachments/PCIe-P2P.png)

## NVLink and NVSwitch

NVLink provides high-bandwidth device links. NVSwitch connects multiple links through a switching fabric, extending the set of GPU pairs that can communicate over NVLink. Aggregate bandwidth per GPU can be much higher than the rate available to a single flow.

![A switched fabric allows several GPU pairs to exchange data concurrently.](/media/posts/communication/Attachments/NVSwitch.png)

Transfer rates require a direction and a scope. PCIe Gen3, Gen4, and Gen5 x16 offer roughly 16, 32, and 63 GB/s **per direction** before packet overhead. Adding both directions roughly doubles those values. For comparison, the advertised aggregate bidirectional rates for an H100 SXM and a B200 GPU are about 900 GB/s and 1.8 TB/s respectively. These figures describe specific configurations.

## RDMA between machines

A conventional socket path may copy application data into kernel buffers before a NIC reads it. Remote direct memory access lets a capable NIC access registered buffers under configured permissions. CPUs still establish connections, manage memory registration, and coordinate completion. GPU Direct RDMA support can also let a NIC transfer data directly to or from device memory on compatible platforms.

![Registered memory and NICs on the two hosts participate in an RDMA transfer.](/media/posts/communication/Attachments/RDMA.png)

**InfiniBand** provides a fabric with native RDMA operations. **RoCE** carries RDMA over Ethernet. RoCEv2 uses UDP/IP encapsulation and can cross routed networks. Congestion management, switch configuration, and the number of competing flows affect both types of deployment.

![Compute nodes connect through network adapters and fabric switches.](/media/posts/communication/Attachments/InfiniBand.png)

## Compare like with like

A 400 Gb/s port has a line rate of 50 GB/s per direction. An 800 Gb/s port has 100 GB/s. Divide bits by eight before comparing with PCIe rates. Then account for protocol overhead, shared uplinks, and simultaneous traffic. A fast GPU fabric cannot remove a bottleneck on the path from the GPU to the NIC.

## Related reading

- [PCI Express System Architecture](https://www.oreilly.com/library/view/pci-express-system/0321156307/0321156307_ch21lev1sec6.html)
- [P2P peer-to-peer on NVIDIA RTX 2080Ti vs GTX 1080Ti GPUs](https://www.pugetsystems.com/labs/hpc/p2p-peer-to-peer-on-nvidia-rtx-2080ti-vs-gtx-1080ti-gpus-1331/)
- [NVIDIA NVLink and NVIDIA NVSwitch Supercharge Large Language Model Inference](https://developer.nvidia.com/blog/nvidia-nvlink-and-nvidia-nvswitch-supercharge-large-language-model-inference/)
- [HPC networking: Introduction to InfiniBand](https://www.cudocompute.com/blog/hpc-networking-introduction-to-infiniband)
