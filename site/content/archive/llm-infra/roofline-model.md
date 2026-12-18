---
url: /blog/llm-infra/roofline-model/
title: Using the Roofline Model to Find Performance Bottlenecks
content_lang: en
date: '2026-05-01T11:55:02.856Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Prefill and Decode Disaggregation
categories:
- ai-infra
show_toc: true
aliases:
- /posts/roofline-model/
- /en/posts/roofline-model/
lastmod: '2026-05-02T07:56:25.000Z'
abbrlink: roofline-model
description: A roofline plot tells me whether a kernel moves enough data to keep the arithmetic units busy.
---

A roofline plot tells me whether a kernel moves enough data to keep the arithmetic units busy. It also gives me a way to check whether a proposed optimization can raise the current ceiling.

## Work, traffic and rates

Let $F$ be the number of floating-point operations and $D$ the bytes transferred across a specified memory boundary. FLOPs measure work. FLOP/s measure speed. For peak throughput $\pi$ and bandwidth $\beta$, arithmetic intensity is $I=F/D$ FLOPs per byte. Even with perfect overlap,

```math
t\ge\max(F/\pi,D/\beta),\qquad P=F/t\le\min(\pi,\beta I).
```

![The sloping bandwidth ceiling meets the horizontal compute ceiling](/media/posts/llm-infra/Attachments/Roofline-Model.png)

The ridge point is $I_*=\pi/\beta$. To its left, reusing data can raise the bound. To its right, higher bandwidth alone leaves the bound unchanged. A measured point far below either line calls for a look at launch costs, occupancy, access patterns and instruction mix.

[Another example of a roofline plot](https://pic4.zhimg.com/v2-cafb93b9a31fca2d7c84951555762e59_1440w.jpg)

## GEMV and GEMM

Multiply an $m\times n$ matrix by an $n\times p$ matrix. Count a multiply-add as two operations. With two-byte elements, a single read of each input and one write of the output give the following optimistic estimates.

```math
\begin{aligned}
F&\simeq2mnp,&D&=2(mn+np+mp),\\
I_{\rm GEMM}&=\frac{mnp}{mn+np+mp},&
I_{\rm GEMV}&=\frac{np}{n+np+p}\quad(m=1).
\end{aligned}
```

For large $n,p$, the vector case approaches one FLOP per byte. Each weight serves one input. At $m=n=p=d$, intensity grows as $d/3$ because more rows reuse the same weights.

For an illustrative dense FP16 peak of 989 TFLOP/s and 3.35 TB/s of HBM bandwidth, the ridge is about 295 FLOPs per byte. A square multiplication crosses that idealized boundary around $d=886$. Check the [H100 specifications](https://www.nvidia.com/en-us/data-center/h100/) for the device variant and sparsity convention. Using a peak that assumes structured sparsity for a dense kernel would roughly double the estimated ridge.

## Related reading

- [Roofline analysis for neural networks](https://zhuanlan.zhihu.com/p/34204282) (in Chinese)
