---
title: KV Cache Compression in LLM Inference
subtitle: Comparing five compression methods and the cost of dequantization
content_lang: en
date: 2026-12-18
author: Nan Lin
draft: false
description: A comparison of KIVI, KVQuant, QServe, MILLION and DiffKV, including their quantization formats, cache footprints, GPU read paths and dequantization costs.
tldr: |
  Five KV compression methods spend their bits differently. KIVI and KVQuant exploit key and value distributions, QServe optimizes integer dequantization, MILLION evaluates keys through product-quantization lookups, and DiffKV assigns precision to individual tokens. Their storage savings translate into faster decoding only when the GPU can recover the attention operands cheaply enough.
categories:
  - ai-infra
tags:
  - Data Compression
  - LLM-Infra
  - LLM-KVCache
show_toc: true
---

A request arrives with a 32K-token contract. The reader wants the delivery date in clause seven. The server has **1 GiB left for this request’s key–value (KV) cache** and must reserve space for up to 1,024 more tokens. Should the scheduler admit it?

The model in this example needs 4 GiB to cache the prompt in FP16. Four bits per element would fill the last gigabyte before the server stored a single scale or generated a word. Two-bit codes would leave 512 MiB to cover both. There’s a second question for the serving team. If the reader asks about late fees next, can the model still look up the appendix?

I’ll compare five papers, KIVI, KVQuant, QServe, MILLION and DiffKV, using the same cache dimensions throughout. The comparison covers the unit of compression, quantization granularity, effective storage, online encoding and the operations required for both attention products. A separate [dequantization analysis](#the-cost-of-dequantization) then puts these read paths under the same bandwidth and arithmetic model.

For each design I’ll count the bytes that stay allocated, trace the work needed to read them and look at an experiment that tests what the model can still retrieve. These costs can move in opposite directions. On an A100, QServe’s first attempt at halving the KV payload made the attention kernel slower.

## What does one decode step read?

### The lifetime of a key and a value

During prefill the model processes the prompt and produces the distribution for the first output token. At each attention layer, a projection of the hidden state at position $i$ gives a query, a key $k_i$ and a value $v_i$. For a single head, let $q$ be the current query, $d$ the head dimension and $T$ the number of visible positions, including the current one. The head computes

$$
s_i=\frac{q^\top k_i}{\sqrt d},\quad
p_i=\frac{e^{s_i}}{\sum_j e^{s_j}},\quad
o=\sum_{i=1}^T p_i v_i.
$$

The keys determine how much weight each position receives. The values determine what comes back from those positions. If a head puts most of its weight on the date in clause seven, an error in the key can move that weight to a different date. An error in the value changes what the head retrieves even when it found the right position.

The next token brings a new query. Causal attention keeps the earlier hidden states unchanged as the document grows, so the model can reuse the keys and values it already computed. Each decode step appends one row to each key and value matrix, then uses the entire visible history for full attention.

This timing matters for evaluation. In [KIVI’s prefill path](https://arxiv.org/pdf/2402.02750v2#page=5), attention uses the original floating-point K and V while the model builds a compressed cache for later steps. A test that scores only the first output token can finish before the model ever reads the compressed prompt. Asking for a multi-token date gives the cache a chance to affect the answer.

### From tensor shape to bytes

For a batch of $B$ independent sequences of length $T$, each layer holds two logical tensors of shape $[B,H_{KV},T,d]$. Fix one request and one KV head. Each tensor is now a matrix with a row per token and a column per channel. A paged implementation can scatter the rows across physical blocks without changing the calculation.

Take a model with 32 layers, 32 query heads, eight KV heads and 128 elements per key or value. Across all layers one token in FP16 costs

$$
32\times8\times\underbrace{2}_{K,V}\times128\times2
=128\ \text{KiB}.
$$

That gives us 4 GiB for 32,768 positions. A second request with an unrelated contract adds another 4 GiB. Both requests use the same weights.[^units]

For $L$ layers and payload widths $b_K,b_V$ in bits, the bytes in the vectors alone come to

$$
M_{\rm payload}=B L H_{KV} T d\,\frac{b_K+b_V}{8}.
$$

| Format | One token, layer and KV head | 32K prompt | 1,024 more rows |
|---|---:|---:|---:|
| FP16 or BF16 | 512 B | 4 GiB | 128 MiB |
| K8V8 | 256 B | 2 GiB | 64 MiB |
| K8V4 | 192 B | 1.5 GiB | 48 MiB |
| K4V4 | 128 B | 1 GiB | 32 MiB |
| K4V2 | 96 B | 768 MiB | 24 MiB |
| K2V2 | 64 B | 512 MiB | 16 MiB |

K4V2 gives each key element four bits and each value element two. Read across that row and there are 232 MiB left in our budget for everything else. Whether that is enough depends on how many elements share the same quantization parameters.

### Why count eight heads when there are 32 queries?

With multi-head attention (MHA), 32 query heads would each have their own K and V. Our prompt would take 16 GiB. [Grouped-query attention (GQA)](https://arxiv.org/pdf/2305.13245v3#page=2) lets four queries share one KV head in this example. They can assign very different probabilities to the same rows. Sharing a single KV head across all 32 queries gives multi-query attention (MQA), which brings the FP16 footprint down to 512 MiB.

Those choices are part of the model. The kernel still controls how often a shared row travels from GPU high-bandwidth memory (HBM) to the compute units. For our GQA model, a single pass over one layer’s 32K history reads 128 MiB of FP16 KV. If each of the four queries per KV head loads the same rows independently, they issue 512 MiB of logical loads. Cache hits or explicit reuse inside a thread block can keep much of that traffic off HBM.

[DeepSeek-V2’s multi-head latent attention (MLA)](https://arxiv.org/pdf/2405.04434v5#page=7) changes the stored object itself. It projects each hidden state into a shorter vector $c_i$. For the content part of a head, write $k_i=U_Kc_i$ and $v_i=U_Vc_i$. Then

$$
\begin{aligned}
q^\top U_Kc_i&=(U_K^\top q)^\top c_i,\\
\sum_i p_i U_Vc_i&=U_V\left(\sum_i p_i c_i\right).
\end{aligned}
$$

The first line moves a transform from thousands of historical keys to one query. The second lets the head sum short vectors before expanding the result. A position-dependent rotation between $q$ and $U_K$ would prevent the first rearrangement. MLA therefore [caches a separate positional key](https://arxiv.org/pdf/2405.04434v5#page=8) alongside $c_i$.

For the rest of the article the checkpoint is fixed. We have eight KV heads and need to make their rows cheaper to keep.

## Five methods, one cache

Before studying the individual kernels, compare what they write into that logical matrix. Four of the methods preserve all token positions. DiffKV can also reduce the number of retained positions.

| Method | Representation | K and V granularity | Calibration |
|---|---|---|---|
| [KIVI](https://arxiv.org/pdf/2402.02750v2#page=5) | Uniform INT2, also INT4 | K groups along tokens, V along channels | Online group ranges |
| [KVQuant](https://arxiv.org/pdf/2401.18079v6#page=6) | Non-uniform scalar codes, optional sparse outliers | Pre-RoPE K per channel, V per token | Offline K ranges and layer-wise levels, online V ranges |
| [QServe](https://arxiv.org/pdf/2405.04532v3#page=6) | Uniform INT4 | Dynamic per-head ranges for K and V, smoothed K | Offline smoothing, online range calculation |
| [MILLION](https://arxiv.org/pdf/2504.03661v2#page=4) | Product-quantization indices | Groups of coordinates within each K or V vector | Offline codebooks, online centroid assignment |
| [DiffKV](https://arxiv.org/pdf/2412.03131v3#page=5) | Mixed-width integer codes with optional eviction | Different precision per token and KV head | Offline threshold calibration, online importance scores |

The distinction between KIVI and KVQuant is primarily how they define a scalar code's meaning. KIVI finds a uniform range for a small group of elements. KVQuant learns the reconstruction levels and separates extreme values from the dense codes. QServe keeps a uniform integer format and transforms the distributions before quantization. The transformation reduces the pressure to use fine-grained groups or an exception path.

MILLION changes what a code represents. A single index selects a subvector, so the query can evaluate candidate subvector products before reading the historical indices. DiffKV changes where precision goes. It chooses the bit width of each retained token and organizes memory pages by precision.

Each method makes a trade at a different point in the read path. The following sections derive those decisions and their implications for decoding cost.

## Which numbers should share a scale?

### The cost of a scale

A two-bit code can select one of four numbers. [KIVI, §3.1](https://arxiv.org/pdf/2402.02750v2#page=3) uses a uniform grid within each group. Let $a$ and $b$ be the smallest and largest elements in a group and let $r$ be the number of bits. The encoder writes $u$ and the decoder reconstructs $\hat x$.

$$
\begin{aligned}
\Delta&=\frac{b-a}{2^r-1},\\
u&=\operatorname{round}\left(\frac{x-a}{\Delta}\right),\\
\hat x&=a+\Delta u.
\end{aligned}
$$

For $[0,1,2,12]$, the four available levels are $0,4,8,12$. The value 1 rounds to 0. Replace the 12 with a 3 and the encoder can preserve all four elements exactly. Which numbers share the range matters as much as the bit width.[^constant]

Small groups limit the damage one large element can do, but each group needs its own range. Suppose we store the minimum and step size in FP16. A group of 32 two-bit codes occupies eight bytes. The two parameters add four bytes, bringing the average to **three bits per element**. Halving the group size raises the average to four bits.

### KIVI groups keys by channel and values by token

KIVI found that some key channels repeatedly take large values. Consider three consecutive keys.

$$
K=\begin{bmatrix}
0.1&12&0.3&0.2\\
0.2&15&0.1&0.4\\
0.3&13&0.2&0.1
\end{bmatrix}.
$$

Across the first row the step is about 3.97. All three small entries reconstruct as 0.1. Down the first column the step is about 0.067. The 12 and 15 now affect only the second column. Holding the channel fixed and grouping consecutive tokens is **per-channel quantization**.

For values, think about who will use the result. Suppose a head assigns probability 0.99 to the date and 0.01 to a nearby qualification. In one value channel those positions hold 1 and 12. The output in that channel is $0.99\times1+0.01\times12=1.11$. If the two values share a group with a zero, the two-bit grid above rounds 1 to 0 and preserves 12. The output falls to 0.12.

The qualification received only 1% of the attention and still set the precision of the date. Grouping adjacent channels within a single row confines that effect to one position. KIVI uses this **per-token quantization** for V.

[KIVI, Table 2](https://arxiv.org/pdf/2402.02750v2#page=4) measures both the reconstruction error and the error in the operation that consumes the tensor. These are the paper’s relative error statistics for Llama-2-13B, averaged across heads and layers. Lower is better.

| Quantity measured | Per token | Per channel |
|---|---:|---:|
| Key reconstruction | 13.67 | 4.55 |
| Attention probabilities after quantizing K | 47.00 | 9.60 |
| Value reconstruction | 4.57 | 3.73 |
| Attention output after quantizing V | 3.55 | 49.89 |

If I selected the V layout by reconstruction error, I’d pick the column groups. The last row shows the price of that decision. With the attention probabilities held fixed, the output error grows by **14×**. The [error calculation](#how-key-and-value-errors-reach-the-output) explains when a large reconstruction error can have little influence on a particular query.

### What happens when the next row arrives?

A new value already has all its channels. A new key may still be waiting for the other 31 tokens in its group. Recomputing a channel’s scale every time a new extreme arrives would invalidate the codes that used the old scale.

[KIVI, Algorithm 1](https://arxiv.org/pdf/2402.02750v2#page=12) solves this by closing groups in batches. Take a group size $G=32$ and a residual length $R=128$. Each time 128 floating-point keys accumulate, KIVI quantizes four groups of 32 per column and clears the key buffer. The value buffer works as a sliding window. It holds the latest 128 rows in FP16 and quantizes the oldest row as it leaves.

[![Each shaded group shares one scale. At 130 positions the first 128 keys have been compressed, while only two values have left the floating-point window.](Attachments/kvcache-compression-papers/kivi-layout.svg)](Attachments/kvcache-compression-papers/kivi-layout.svg)

Prefill a 129-token prompt, then feed the first generated token back into the model. The first row below shows the cache for that query. Positions start at one.

| Positions | Packed K | FP16 K | Packed V | FP16 V |
|---:|---|---|---|---|
| 130 | 1–128 | 129–130 | 1–2 | 3–130 |
| 255 | 1–128 | 129–255 | 1–127 | 128–255 |
| 256 | 1–256 | Empty | 1–128 | 129–256 |
| 257 | 1–256 | 257 | 1–129 | 130–257 |

At position 130, concatenate the two sets of key scores after row 128 and apply softmax over all 130 positions. Now split those probabilities **after row 2** for the value products. Multiply the first two weights by the corresponding reconstructed values and the other 128 by the FP16 rows, then add the two output vectors.

A kernel that uses the K boundary for both products would look for 126 values in the wrong buffer. KIVI fuses dequantization into the individual matrix products, so it can consume each packed region without first writing out a full FP16 copy.

The floating-point rows also affect quality. In [Table 3](https://arxiv.org/pdf/2402.02750v2#page=8), Llama-2-7B scores 13.50 on GSM8K in FP16. Simulating the same two-bit grouping on every position gives 5.76. With the residual buffers, KIVI-2 scores 12.74.

### The cache shrinks at position 256

At exactly 32K tokens, every key group has closed. Start with 512 MiB of codes and add 256 MiB of group parameters. Replacing the last 128 rows of V with FP16 adds another 6.5 MiB. The result is **774.5 MiB** of live data under our layout assumptions.

[![Estimated live KV bytes over the first 512 positions. Every 128th append converts the key buffer in one batch. The value window stays full after the first 128 tokens.](Attachments/kvcache-compression-papers/kivi-storage.svg)](Attachments/kvcache-compression-papers/kivi-storage.svg)

The step from 255 to 256 takes the cache from 18.93 MiB down to 12.50 MiB. A profiler that samples only at multiples of 128 misses every local maximum. Across the next 1,024 appends after our 32K prompt, the largest [post-append footprint](#peak-live-bytes-during-generation) occurs at position 33,791. It is **804.93 MiB**, slightly larger than the 798.5 MiB at the end.

Can we avoid waiting for a full group of keys and still protect the outlier channels? That depends on how predictable the range of a channel is across documents.

## KVQuant and the cost of storing unrotated keys

[KVQuant, §3.6](https://arxiv.org/pdf/2401.18079v6#page=6) estimates a range for each key channel from calibration data. A new key can then use its column’s parameters immediately. Values vary more from token to token, so the encoder derives their parameters from each incoming row.

For this to work, a channel that tends to be large during calibration should still be large when the server reads a new document. The position encoding can move that magnitude into another channel.

### Does the rotation belong on the write or the read?

Rotary position embedding (RoPE) rotates pairs of query and key coordinates through a position-dependent angle $\theta_i$. A key pair $(x,y)$ becomes

$$
(x\cos\theta_i-y\sin\theta_i,\;
 x\sin\theta_i+y\cos\theta_i).
$$

Take the same pair $(12,0)$ at two positions and rotate it by 0° and 45°. The resulting pairs are $(12,0)$ and approximately $(8.49,8.49)$. Down the second column, a constant zero has become a range from 0 to 8.49. Across the second row, the maximum has fallen from 12 to 8.49. A row containing otherwise small entries might now be easier to quantize.

KVQuant tried both orders on LLaMA-7B. The entries below are WikiText-2 perplexities for uniform three-bit quantization. Lower is better. Both experiments group V by token. FP16 scores 5.68.

| K grouping | Encode before RoPE | Encode after RoPE |
|---|---:|---:|
| [Per channel, Table 10](https://arxiv.org/pdf/2401.18079v6#page=18) | 6.23 | 7.05 |
| [Per token, Table 20](https://arxiv.org/pdf/2401.18079v6#page=25) | 14.68 | 10.87 |

The preferred order reverses with the grouping axis. KVQuant uses the first row. It stores unrotated keys, so every decode step must reconstruct each historical key and apply the rotation for its original position. The authors fuse that rotation into the key matrix–vector product. A benchmark of unpacking alone would miss this extra work.

### Where should eight levels go?

Three bits still give us eight choices. If most entries cluster near zero, a uniform grid spends several of them on values that hardly occur. KVQuant normalizes each group to $[-1,1]$ and learns separate sets of reconstruction levels for K and V in each layer. The scale and offset map those shared levels back to the range of a particular column or row.

For normalized samples $x_j$ and levels $c_m$, the fitting problem has the form

$$
\min_{c_1,\ldots,c_8}\sum_j w_j\min_m (x_j-c_m)^2.
$$

With equal weights this is one-dimensional k-means. [KVQuant, §3.3](https://arxiv.org/pdf/2401.18079v6#page=5) uses a diagonal approximation to the Fisher information to estimate how sensitive the model loss is to each element. It also accounts for the scale used to normalize the group. A small miss in normalized units can become a large error in a high-magnitude channel.

The weights make a measurable difference. In [Table 11](https://arxiv.org/pdf/2401.18079v6#page=19), the uniform three-bit grid scores 6.23 on LLaMA-7B. Unweighted k-means makes perplexity worse at 6.84. Fisher weighting brings it to 6.01, and including the channel scales gives 5.94. Here the choice of fitting objective matters more than the freedom to move the eight levels.

### How expensive is the last 1%?

Return to the 12 in $[0,1,2,12]$. Store it separately with its index and the entire grid is available to the other three values. KVQuant sets outlier thresholds per key channel and per value token. It calibrates the former offline and computes the latter online. It also keeps the first token in FP16 because that position often attracts substantial attention even when it carries little semantic content.

[Table 1](https://arxiv.org/pdf/2401.18079v6#page=7) pairs WikiText-2 perplexity on LLaMA-7B with a separate estimate of KV capacity at 128K positions. The FP16 reference is 5.68 and 64.0 GB in the paper’s units. The [capacity calculation](https://arxiv.org/pdf/2401.18079v6#page=22) includes sparse values and indices.

| Code | Dense PPL | PPL with 1% sparse | KV size | FP16 / KV |
|---|---:|---:|---:|---:|
| 4 bits | 5.72 | 5.69 | 16.0 → 17.3 GB | 3.7× |
| 3 bits | 5.87 | 5.75 | 12.0 → 13.3 GB | 4.8× |
| 2 bits | 7.23 | 6.01 | 8.0 → 9.3 GB | 6.9× |

Each row spends about 1.3 GB on the exception path. That buys a 0.03 reduction in perplexity at four bits and 1.22 at two bits. Giving up a level to a rare value is much more expensive when there are only four to start with.

Now consider a read. Write the value matrix as a dense approximation $V_d$ plus a sparse correction $E$. The kernel needs both $p^\top V_d$ and $p^\top E$. For the second product it must load indices, find the corresponding entries and distribute uneven amounts of work across threads. The [implementation in Appendix R](https://arxiv.org/pdf/2401.18079v6#page=25) stores sparse K by column and sparse V by row in their respective multiplication layouts, so each incoming token can append to the end of both structures.

[![KVQuant on an A6000 with Llama-2-7B-32K. Each colored bar includes packing, the dense four-bit product and the sparse correction for 1% of elements.](Attachments/kvcache-compression-papers/kvquant-latency.svg)](Attachments/kvcache-compression-papers/kvquant-latency.svg)

In [Table 22](https://arxiv.org/pdf/2401.18079v6#page=26) the 16K value product spends 62.0 microseconds on the dense part and **58.2 microseconds on the sparse 1%**. The reported total including packing is 124.5 microseconds, down from 203.7 for FP16.[^timing] Even this small fraction of exceptions takes nearly half the time. How much work would remain if every element used an ordinary four-bit integer?

## Why did QServe’s first KV4 kernel slow down?

[QServe, §5.3 and Table 1](https://arxiv.org/pdf/2405.04532v3#page=10) starts with TensorRT-LLM’s KV8 decode attention kernel. The authors replace static, per-tensor eight-bit accesses with dynamic, per-head four-bit ones. This changes both the payload and the handling of quantization parameters. On A100 the first implementation loses at every length below.

| Sequence length | KV8 | Initial KV4 | Optimized KV4 |
|---:|---:|---:|---:|
| 128 | 0.09 ms | 0.10 ms | 0.07 ms |
| 256 | 0.14 ms | 0.16 ms | 0.11 ms |
| 512 | 0.23 ms | 0.27 ms | 0.16 ms |
| 1,024 | 0.42 ms | 0.48 ms | 0.28 ms |
| 1,536 | 0.62 ms | 0.69 ms | 0.41 ms |

At 1,024 positions the change adds 14% to kernel latency. On L40S the authors report a 1.7× speedup for the initial implementation. The same unpacking work consumes a different fraction of the time available while waiting for memory on the two GPUs.

### Two numbers in a byte

Suppose a load returns `0xD3`. The low four bits encode 3, the high four encode 13. With an integer zero point of 8 and a scale of 0.25, the two reconstructed values are $-1.25$ and $1.25$. Here is the scalar work behind two terms of a dot product.

```cpp
uint8_t packed = load_from_memory();
int q0 = packed & 0x0F;
int q1 = (packed >> 4) & 0x0F;

float x0 = (float(q0) - zero) * scale;
float x1 = (float(q1) - zero) * scale;
score += query0 * x0 + query1 * x1;
```

QServe estimates about five arithmetic and logic operations per element for masking, shifting, converting, subtracting and multiplying. At two elements per byte, unpacking alone costs roughly ten operations per payload byte. The authors put the A100 FP32 CUDA core roofline crossover at 9.8 operations per byte. The arithmetic units can run out of capacity before the kernel gets to the dot product.

One way to avoid individual integer conversions uses the spacing of FP16 numbers. Between 1,024 and 2,048, adjacent representable numbers are one unit apart. Insert the bits for 3 into the low mantissa bits of FP16 1,024 and the result represents 1,027. The bias of 1,024 can be removed along with the zero point. Packed bit operations let the kernel handle several elements at once.[^fp16]

QServe reports about two operations per element for its optimized conversion. It also uses FP16 arithmetic, simplifies address calculations and prefetches scales and zero points. The resulting 1,024-position kernel takes 0.28 ms. Both KV4 implementations dequantize inside attention. Fusion saves a round trip through HBM for an expanded tensor, but the instructions that run inside the fused kernel still matter.

### How does one scale per head survive the outlier channels?

KIVI isolated large key channels. QServe instead makes them smaller before encoding. Divide one key channel by eight and multiply its query channel by eight. The contribution to the dot product stays the same in exact arithmetic. Written with a diagonal matrix of channel scales, [SmoothAttention, Equations 7–9](https://arxiv.org/pdf/2405.04532v3#page=6) uses

$$
(Q\Lambda)(K\Lambda^{-1})^\top=QK^\top.
$$

The floating-point query can accommodate the larger magnitude. The compressed key now shares its range more evenly across channels. To fold this transformation into the projection weights, the scales must commute with RoPE. Stretching just the horizontal axis before a 90° rotation gives a different result from stretching it afterward. Scaling both axes of each rotary pair equally fixes the problem.

[Figure 16](https://arxiv.org/pdf/2405.04532v3#page=14) separates the quality effect from the throughput change on Llama-2-7B. With the weight transformations in place, moving from KV8 to KV4 raises WikiText-2 perplexity from 5.66 to 5.80 and L40S throughput from 1,538 to 2,254 tokens/s. Adding SmoothAttention brings perplexity back to 5.75 at the same reported throughput.

### The two fours in W4A8KV4

The first four describes stored weights. The second describes stored KV. They feed different arithmetic units.

| Operation | Loaded from HBM | Reconstructed operand | Compute |
|---|---|---|---|
| Linear layer | INT4 weights | INT8 weights | INT8 Tensor Core products with INT32 accumulation |
| Decode attention | INT4 keys and values | FP16 tiles | Query–key products and weighted sums of values |

Why bother expanding a weight to eight bits? Suppose two groups in a dot product each give an integer partial sum of 10, with scales 1 and 4. The result is $10\times1+10\times4=50$. If the integer accumulator has already combined the two groups into 20, the information needed to recover 50 is gone. Grouped W4A4 therefore pays for scaling partial sums inside the main loop.

[QServe’s progressive group quantization](https://arxiv.org/pdf/2405.04532v3#page=5) first quantizes a weight channel to INT8, then compresses groups of those integers to INT4 using integer scales. It restricts the first stage to $[-119,119]$ to leave room for rounding on reconstruction. Restoring each group to the channel’s INT8 scale before multiplication lets the Tensor Cores accumulate across groups. The floating-point channel and activation scales can wait until the end.

For a key, the immediate consumer is a query. If many historical keys use the same few possible values, it might be cheaper to multiply the query by those possibilities once.

## MILLION computes the dot products before reading the codes

### One index for several coordinates

KVQuant uses an index to represent one number. Imagine plotting two adjacent channels as a point in the plane. If their values tend to track each other, the samples form a narrow diagonal band. Four bits per coordinate give a $16\times16$ grid with many empty intersections. An eight-bit index can select any of 256 points placed along the band.

[MILLION, §III](https://arxiv.org/pdf/2504.03661v2#page=4) applies product quantization (PQ) to keys and values sampled from the model. Split each vector into $M$ subvectors and fit a separate k-means codebook for each subspace. At write time, find the nearest centroid in each codebook and store its index. Two subspaces with 256 centroids each give $256^2$ possible reconstructions from just $2\times256$ stored centroids. The full set of possible vectors is the Cartesian product of the smaller sets.

For a 128-dimensional key, take 64 pairs and one byte per pair. That gives 64 bytes per key and another 64 per value. The indices alone would take 1 GiB for our prompt. A set of FP16 key centroids costs another $64\times256\times2\times2=65{,}536$ bytes. The indices grow with the sequence, while the same centroids can serve many positions.[^pq]

### Building a table for one query

Shrink the example to $q=(2,1,1,-1)$ and two subspaces. Each has two centroids. Compute the dot product of each query slice with each candidate.

| Index | Centroid A | Dot with $(2,1)$ | Centroid B | Dot with $(1,-1)$ |
|---:|---|---:|---|---:|
| 0 | $(1,0)$ | 2 | $(0,1)$ | −1 |
| 1 | $(1,2)$ | 4 | $(3,1)$ | 2 |

A key stored as the pair of indices $(1,0)$ selects 4 from the first table and $-1$ from the second. Its scaled score is $(4-1)/\sqrt4=1.5$. Expanding the key to $(1,2,0,1)$ and taking the dot product gives the same answer.

Every other key with first index 1 reuses that 4. If $C_m[j]$ is centroid $j$ in subspace $m$ and $u_{im}$ is the stored index at position $i$, the computation is

$$
D_m[j]=q_m^\top C_m[j],\qquad
\hat s_i=\frac{1}{\sqrt d}\sum_m D_m[u_{im}].
$$

The codebooks persist across steps. The table $D$ belongs to one query. In our 128-dimensional example that query needs $64\times256=16{,}384$ entries, or 32 KiB if held in FP16. With 128 historical positions, at most half the entries in each subspace can be used. At 32K positions the average entry serves 128 lookups. The costs that remain per position include reading the indices, gathering table entries and summing them.

### Values and newly generated tokens

All keys share a query. Each value gets its own probability $p_i$. On the value side, the kernel looks up a centroid vector, multiplies it by that position’s probability and accumulates the result into the corresponding output coordinates.

Finding the nearest centroid for a new key and value also takes work. [MILLION, Figure 5](https://arxiv.org/pdf/2504.03661v2#page=5) puts batched encoding on a lower-priority CUDA stream. The main stream attends to the indexed history and a recent buffer of full-precision rows. [Online softmax](#combining-attention-over-two-regions) combines both regions under one normalization. The recent buffer lets attention proceed while the encoder catches up.

[Table IV](https://arxiv.org/pdf/2504.03661v2#page=6) provides a direct comparison of three of the methods at four bits. The authors report average time per output token (TPOT) for 100 generated tokens with Llama-2-7B on an A40. Times below are in milliseconds.

| Prompt | FP16 | KIVI | KVQuant | MILLION |
|---:|---:|---:|---:|---:|
| 1K | 32.53 | 46.69 | 75.73 | 30.36 |
| 2K | 35.64 | 46.88 | 73.92 | 31.57 |
| 4K | 42.04 | 46.92 | 75.34 | 34.05 |
| 8K | 54.83 | 47.86 | 74.90 | 38.34 |
| 16K | 80.49 | OOM | 78.17 | 46.53 |
| 32K | 132.97 | OOM | 90.16 | 63.41 |

At 1K, KIVI and KVQuant are slower than FP16 despite the smaller codes. KIVI overtakes FP16 by 8K and KVQuant by 16K. At 8K, MILLION takes about 80% of KIVI's time and 51% of KVQuant's time. By 32K, its speedup over FP16 reaches 2.10×. These are the implementations and configurations evaluated by MILLION's authors. Its OOM entries describe that setup, whose temporary allocations and model execution also consume memory.

Figure 7 attributes savings to both attention and the tensor concatenation used to extend the cache. A paged server that already appends in place has less concatenation time to recover. The measured TPOT captures the combined effect of the representation, kernels and runtime implementation.

On WikiText-2, [Table II](https://arxiv.org/pdf/2504.03661v2#page=5) gives 5.12 perplexity for FP16 and 5.21 for four-bit MILLION. Storing 1% of outliers separately [brings 5.21 to 5.18](https://arxiv.org/pdf/2504.03661v2#page=6). For this codebook the small remaining gain has to pay for a second, sparse read path.

So far every position in the contract survives and full attention still visits each of them. The next decision is whether the model needs all those positions for the question at hand.

## Which rows can the server afford to forget?

### Choosing survivors during prefill or decode

A sliding window keeps the latest rows and discards older ones as new tokens arrive. Clause seven may be long gone by the time the reader asks for the date.

[H₂O](https://arxiv.org/pdf/2306.14048v2#page=5) reserves some slots for recent tokens and others for positions that have repeatedly attracted attention. Each step adds the attention received by a position to its accumulated score. When space runs out, low-scoring entries outside the recent window can be evicted. A definition near the beginning that later clauses cite repeatedly can survive a long generation.

If the question follows the contract, the end of the prompt already tells us something about the reader’s interests. [SnapKV’s pseudocode](https://arxiv.org/pdf/2404.14469v2#page=5) takes an observation window at the end of the prompt. For each head, sum the attention that queries in that window assign to each earlier position. Pool the scores along the sequence so neighbors of a high-scoring token have a chance to survive. Gather the top positions and append the intact observation window.

Give each head 4,096 slots and use 128 of them for observation. That leaves room for 3,968 earlier positions. With our model, the retained FP16 prompt takes **512 MiB**. That is exactly the payload of two-bit codes for all 32K positions. One layout preserves eight times as many positions. The other gives every surviving element eight times as many bits.

Now the reader asks about late fees. If the first question led a head to discard the appendix, that head has no stored key for the new query to score there. The server would need another copy or a way to recompute the missing state. The [single-row eviction calculation](#the-cost-of-deleting-one-row) shows why even a good estimate of the next attention weight is only part of the decision.

### Skipping a page for one query

[Quest](https://arxiv.org/pdf/2406.10774v1#page=4) can change its selection with every query. It keeps the history and records each page’s minimum and maximum key coordinate, $m_j$ and $M_j$, for every channel $j$. For any key $k_i$ on that page,

$$
q^\top k_i\leq U(q)=\sum_j\max(q_jm_j,q_jM_j).
$$

The maximum handles either sign of $q_j$. If the page contains just $(3,0)$ and $(0,3)$ and the query is $(1,1)$, the bound is 6. Both actual dot products are 3. The bound can combine extrema from different rows, so a page with a high bound can disappoint.

Quest ranks pages by this estimate and computes attention on the selected pages. For a head reading 4,096 of 32,768 positions, the selected KV payload falls to one eighth, plus the cost of reading summaries and selecting pages. The next query can bring the appendix back. The full 4 GiB history and its summaries still need storage, so this optimization alone cannot admit our request.

## How DiffKV returns memory to the scheduler

### Spending more bits on a key than on its value

Suppose an old row may matter again but rarely attracts attention. We could keep it at lower precision before deciding to evict it. Which half of the row should get the extra bits?

[DiffKV, Figure 8](https://arxiv.org/pdf/2412.03131v3#page=10) compares K8V4 with K4V8. Both spend 12 bits per pair of elements. On Qwen2.5-7B, K8V4 stays close to FP16 on GSM8K and HumanEval+, while K4V8 falls close to zero on both. Preserving an accurate value helps little if the query assigns its weight to the wrong row.

DiffKV gives important positions K8V4, allows less important ones to use K4V2 and can drop low-scoring positions. Each request and each KV head gets its own allocation. One head can keep many clauses while another keeps a handful of references to dates.

### When does a row change precision?

For a prompt of length $N$, let $p_{t,i}$ be the probability that the query at position $t$ assigns to an earlier position $i$. [DiffKV, §4](https://arxiv.org/pdf/2412.03131v3#page=6) averages the attention a position receives from later queries,

$$
a_i=\frac{1}{N-i}\sum_{t=i+1}^N p_{t,i}.
$$

An early position has had more opportunities to collect votes. Dividing by $N-i$ accounts for that exposure. For queries sharing a KV head, DiffKV takes the maximum across the associated heads. The latest $W$ tokens have had few opportunities, so they stay at high precision. The paper typically uses $W=64$.

A query attending uniformly to its first $i$ positions would assign each $1/i$. The prompt policy uses this as a reference. Outside the window, scores above $\alpha_h/i$ get K8V4, scores below $\alpha_l/i$ get evicted and the middle range gets K4V2.

During generation, one candidate leaves the window per step. Algorithm 1 compares it with thresholds based on the current length $N$. If it joins a tier, the policy also checks the lowest-scoring member of that tier for demotion or eviction. A step can therefore change the representation of an older row without reranking the entire history for a new allocation.

The [calibration results in §7.2](https://arxiv.org/pdf/2412.03131v3#page=11) matter when interpreting the speedups. The authors disable the low-precision tier for Qwen2.5-7B. For QwQ-32B they use $\alpha_h=3$ and $\alpha_l=0$. Attention scores are nonnegative, so the latter setting rules out eviction by the low threshold. The largest throughput gain in the paper comes from a configuration that can keep every position.

### From shorter rows to free pages

Consider a head that keeps a quarter of its positions at K8V4, half at K4V2 and discards the rest. The average payload per original position is $0.25\times192+0.5\times96=96$ bytes, the same as K4V2 everywhere. If every row still occupies a 192-byte slot, those savings leave holes scattered through the allocation. A new request needs usable pages.

[DiffKV, §5.2](https://arxiv.org/pdf/2412.03131v3#page=7) allocates fixed-size physical pages. Each page holds one precision tier and contains keys, values, their respective quantization parameters, scores and position IDs. More rows fit on a low-precision page. A head’s page table grows from both ends, with high-precision page IDs on the left and low-precision IDs on the right.

In the [eight-token example in Figure 6](https://arxiv.org/pdf/2412.03131v3#page=8), a page holds two high-precision rows or four low-precision rows. Prefill initially reserves four pages for each of two heads. Once the scores are available, head A needs one page of each kind. Head B needs two high-precision pages and one low-precision page.

[![Head A releases pages 6 and 7. Head B releases page 11. The positions in the free list are consecutive even though the physical page IDs are not.](Attachments/kvcache-compression-papers/diffkv-pages.svg)](Attachments/kvcache-compression-papers/diffkv-pages.svg)

Suppose the tail of the GPU’s circular free list points to slot 20. Both heads need to append their page IDs. An exclusive prefix sum over the counts $[2,1]$ gives offsets $[0,2]$. A writes pages 6 and 7 to slots 20 and 21. B writes page 11 to slot 22. Advance the tail by three, wrapping at the end of the array. Allocation works the same way from the front.

This example also exposes a constraint on admission. **Prefill reserves eight pages before it returns three.** A server with only five free pages cannot run that allocation sequence just because the final state fits. During generation the implementation allocates pages as tiers fill and recycles the request’s pages at completion. A single eviction can free a slot for that request without freeing a page for another one.

### Reading two tiers in one attention kernel

[DiffKV, §6.2](https://arxiv.org/pdf/2412.03131v3#page=9) traverses high-precision pages first and then low-precision pages. The two products inside attention favor different layouts. For a key, a thread can load several adjacent channels, multiply by query elements and reduce them into one partial score. For a value, each output channel needs its own accumulator. Expanding too many channels at once raises register pressure. The kernel vectorizes value loads across tokens instead, so several loaded elements contribute to the same output channel.

All tiers share one softmax denominator. Very long sequences can be partitioned across thread blocks and combined with the same reduction that MILLION uses for compressed and recent history.

### Where did the 5.4× throughput come from?

[DiffKV, Table 1](https://arxiv.org/pdf/2412.03131v3#page=13) reports that Llama3-8B uses 19.3% of the FP16 KV memory on GSM8K and scores 75.7 against 76.3 for FP16. On HumanEval+ it uses 27.6% and scores 48.0 against 50.0. Even with the same checkpoint, the application changes how much history each head retains at each precision.

For the throughput experiment, [Figure 17](https://arxiv.org/pdf/2412.03131v3#page=14) uses 1,000 sequences sampled from MATH on 48 GB L40 GPUs with FP16 weights. Each ratio uses vLLM on the same model as its baseline. The cap is the maximum generation length, and batch is the achieved batch size.

| Model | GPUs | Cap | Batch | Throughput |
|---|---:|---:|---:|---:|
| Llama3-8B | 1 | 4K | 2.4× | 2.0× |
| Llama3-70B | 4 | 4K | 3.4× | 1.9× |
| Qwen2.5-7B | 1 | 4K | 2.3× | 1.9× |
| Qwen2.5-32B | 2 | 8K | 5.3× | 5.2× |
| QwQ-32B | 2 | 16K | 5.9× | 5.4× |

In the last row, the average batch grows from 2.7 requests to 15.9. A single weight read can now serve more queries. For the quality comparison on the same model and task, [Table 3](https://arxiv.org/pdf/2412.03131v3#page=13) reports a MATH score of 90.6 for both FP16 and DiffKV at 26.8% of the FP16 KV memory.

For someone already waiting for an answer, the fixed-batch measurement is more relevant. In Figure 15(b), at batch eight and sequence length 4,096, the authors report a 1.4–1.6× speedup for one batch. The 5.4× number answers how much work a busy server finished when it could use the extra space.

## Comparing the actual storage layouts

The nominal bit width is only the first term in the cache footprint. Each method adds different quantities of information needed to reconstruct the same number of original elements. Revisit the 32K prompt with 32 layers and eight 128-dimensional KV heads.

| Method and example configuration | Packed payload | Additional stored data | 32K capacity |
|---|---:|---|---:|
| FP16 | 4 GiB | None | 4 GiB |
| KIVI K2V2 | 512 MiB | Group ranges, FP16 tails | 774.5 MiB |
| KIVI K4V4 | 1 GiB | Group ranges, FP16 tails | 1,285.5 MiB |
| KVQuant K2V2 | 512 MiB | Per-vector ranges, layer levels, sparse values and indices, first token | Depends on outliers |
| QServe K4V4 | 1 GiB | Per-head scale and zero point | 1,088 MiB |
| MILLION, 8-bit codes for coordinate pairs | 1 GiB | Codebooks, recent FP16 rows | More than 1 GiB |
| DiffKV K8V4 + K4V2 | 768 MiB in the example below | Quantization parameters, scores, positions, page alignment | Depends on precision allocation |

These are layout calculations for the common model. KIVI uses $G=32$, $R=128$ and two FP16 parameters per group. QServe's example assumes two FP16 parameters for each K and V vector, or eight bytes per token and KV head in addition to the 128-byte payload. Actual page sizes and buffer reservations depend on the implementation. For DiffKV, the illustrative split is 25% of positions in K8V4, 50% in K4V2 and 25% evicted.

The table explains why two four-bit caches can differ substantially even before the GPU reads them. With $G=32$, KIVI uses four scales and four offsets per 128-dimensional value vector, while its key groups span rows. At four bits, two FP16 parameters per group of 32 cost an additional bit per element. A pair of FP16 parameters per 128-dimensional vector costs only a quarter of a bit per element.

KVQuant's sparse exception path adds a different kind of metadata. In Table 1, on its own LLaMA-7B geometry, keeping 1% of elements separately brings the estimated two-bit capacity from 8.0 to 9.3 GB. MILLION concentrates its metadata in reusable codebooks but has to retain the recent floating-point rows until the encoder finishes. DiffKV's capacity varies with the input because the importance scores determine the precision mix. [KVQuant, Table 1](https://arxiv.org/pdf/2401.18079v6#page=7), [MILLION, Figure 5](https://arxiv.org/pdf/2504.03661v2#page=5), [DiffKV, §5.2](https://arxiv.org/pdf/2412.03131v3#page=7).

## The cost of dequantization

The core performance question is whether reading a smaller cache saves enough memory traffic to pay for recovering the operands. During decode, each history row may be read hundreds or thousands of times. Even a relatively expensive encoder can amortize its work over those reads. Dequantization, by contrast, sits on the path to every new token.

### Three different places to recover the operands

For ordinary scalar quantization, a stored integer code $u$ represents a floating-point value $\hat x=a+su$. Consider what happens when an attention kernel needs that value.

| Execution path | Operations on the history | Intermediate FP16 data |
|---|---|---|
| Separate dequantization kernel | Read packed codes, reconstruct, write FP16, launch attention | Full history in GPU memory |
| Fused dequantization | Load codes and parameters, reconstruct a tile, consume it in attention | Tile in registers or shared memory |
| Computation on indices | Load indices and evaluate a lookup or a transformed product | No expanded key tile needed for the score calculation |

KIVI, QServe and DiffKV use the second approach for their compressed integer data. KVQuant also consumes compressed data within its multiplication kernels, with a non-uniform lookup, sparse correction and positional rotation. MILLION uses the third approach for key scores and still recovers value subvectors for the weighted sum.

Let $F$ be the bytes in an FP16 cache and $C$ the bytes in the compressed representation, including its parameters. Assume one streamed pass with no cache reuse between the full-history conversion and attention kernels. Separate materialization moves approximately

$$
B_{\rm separate}=C+2F,
\qquad B_{\rm fused}\approx C.
$$

The additional $2F$ comes from writing and reading the reconstructed history. These are KV traffic estimates only. They exclude queries, outputs, temporary softmax state and new-row writes.

At 32K positions, our model has 128 MiB of FP16 KV per layer. With ideal four-bit codes, $C=32$ MiB. A separate dequantization pass and attention would move 288 MiB, or 2.25 times the original FP16 KV traffic. Fused reconstruction would move only 32 MiB of codes plus any metadata excluded from this idealized example.

The following table shows the same calculation at several widths. The time column uses an illustrative sustained bandwidth of 2 TB/s, with decimal terabytes and binary MiB.

| Layout | Bytes read or written per layer | Bandwidth time |
|---|---:|---:|
| FP16 attention | 128 MiB | 67.11 µs |
| Separate INT4 expansion and attention | 288 MiB | 150.99 µs |
| Fused INT4, payload only | 32 MiB | 16.78 µs |
| Fused INT2, payload only | 16 MiB | 8.39 µs |
| Fused INT2 with 32 FP16 metadata bits per 32 elements | 24 MiB | 12.58 µs |

These numbers predict the bandwidth component of a streamed read, before any computation. Actual DRAM traffic can differ when a cache line is fetched more than once, when an intermediate remains in L2, or when several queries share KV data inside a thread block.

### When does bit unpacking become compute-bound?

The fused kernel still needs to unpack the codes, load scales and offsets and reconstruct values. Let $N$ be the number of compressed scalar elements, $b_{\rm eff}$ their effective number of bits including regular metadata, and $c$ the arithmetic and logic operations needed per element to recover them. Let $W$ be sustained memory bandwidth and $P$ the effective rate for those operations.

$$
t_{\rm memory}=\frac{Nb_{\rm eff}}{8W},
\qquad
t_{\rm decode}=\frac{Nc}{P}.
$$

In the ideal case of overlapping loads with reconstruction, the time for this portion is bounded below by

$$
t_{\rm reconstruct}\geq
\max(t_{\rm memory},t_{\rm decode}).
$$

Reconstruction alone can keep pace with memory when

$$
\frac{8c}{b_{\rm eff}}\leq\frac{P}{W}.
$$

The left side counts operations per byte of compressed input. Reducing the bit width increases this intensity unless the decoding algorithm also eliminates operations.

In QServe's estimate, naive INT4 reconstruction takes five arithmetic and logic operations per element, while the optimized path takes about two. Four-bit payloads therefore need approximately 10 or 4 operations per byte. The authors estimate the A100 FP32 CUDA-core roofline crossover at 9.8 operations per byte. That explains why the naive INT4 version can exhaust arithmetic capacity even before the full attention calculation. [QServe, §5.3](https://arxiv.org/pdf/2405.04532v3#page=10).

For an illustrative GPU with $W=2$ TB/s and $P=20$ tera-operations/s, the 32K example contains $N=67{,}108{,}864$ scalar KV elements per layer. Assume each is reconstructed once, including for all its associated queries.

| Illustrative format | $c$ | Effective bits | Decode ops per byte | Memory time | Reconstruction ops time |
|---|---:|---:|---:|---:|---:|
| Scalar INT4 | 5 | 4 | 10 | 16.78 µs | 16.78 µs |
| Optimized INT4 | 2 | 4 | 4 | 16.78 µs | 6.71 µs |
| Scalar INT2 | 5 | 2 | 20 | 8.39 µs | 16.78 µs |
| Scalar INT2, group metadata | 5 | 3 | 13.33 | 12.58 µs | 16.78 µs |

The last two rows are analytical scenarios using the same scalar operation count to show the effect of bit width. They are not measurements of KIVI. Different instructions have different throughput and may use different GPU execution pipelines. Register pressure, shared-memory usage and dependencies can also limit how closely a kernel approaches the overlap bound.

Now the result from QServe becomes easier to interpret. Its initial KV4 kernel lost to KV8 because the saved bytes came with extra work. Reducing the conversion count and using FP16 arithmetic improved the balance. A further reduction to two bits would halve the payload again, but the improvement predicted by the table depends on also reducing the work per reconstructed element.

### How the quantization axis changes the computation

The location of a scale relative to the reduction dimension matters. Suppose a whole key vector uses a dynamic scale $s_i$ and floating-point offset $a_i$, so $k_{ij}\approx s_i u_{ij}+a_i$. Its unscaled attention score can be written as

$$
q^\top\hat k_i
=s_i\sum_j q_j u_{ij}+a_i\sum_j q_j.
$$

For values quantized with the same per-vector structure, the corresponding output coordinate becomes

$$
\sum_i p_i\hat v_{ij}
=\sum_i(p_i s_i)u_{ij}+\sum_i p_i a_i.
$$

These identities show where scaling can be folded into a dot product or into the attention weights, provided the operand representation and available instructions support it. The actual kernels may still choose to convert and multiply a tile in FP16.

For per-channel key quantization as in KIVI, each channel has a separate scale shared across a group of tokens. A key score sums over channels, so applying a single scale to the completed score would be incorrect. The kernel can reuse the scales over the token group, or incorporate them into the query coordinates for that group. Per-token value quantization has a similar opportunity to reuse each channel-group scale across the values within the row. The placement of these groups determines the load pattern, the number of parameters resident in registers and the reduction strategy.

### Five papers compared at the read path

The formats now imply distinct sequences of GPU operations for the two attention products.

| Method | Score calculation ($QK^\top$) | Value accumulation ($PV$) | Additional work beyond the payload load |
|---|---|---|---|
| KIVI | Unpack INT2/INT4, reconstruct channel groups, dot product | Reconstruct token groups and accumulate | Group-parameter loads, FP16 tail and separate products |
| KVQuant | Unpack index, lookup level, scale, apply RoPE, dot product | Lookup level, scale and accumulate | Sparse correction for outliers, plus K rotation |
| QServe | Packed bit conversion and FP16 dot product | Packed bit conversion and FP16 accumulation | Dynamic scale and zero point loads |
| MILLION | Query–codebook products, index lookup and sum | Lookup centroid subvectors, multiply and accumulate | Query-dependent lookup table, centroid gathers, recent FP16 buffer |
| DiffKV | Read each precision tier, unpack and reduce | Reconstruct each tier and reduce across tokens | Page-table lookup, mixed-width traversal and metadata; online tier changes |

Read these rows together with the write paths. KIVI closes groups in batches. KVQuant calibrates K ranges and performs online V outlier selection. QServe computes dynamic ranges for new rows. MILLION assigns vector indices asynchronously. DiffKV may demote or remove old rows based on scores. Encoding latency therefore affects prefill and cache updates differently across methods, even in implementations where the resulting read kernels have similar throughput. The implementation details come from [KIVI, Figure 3 and §3.3](https://arxiv.org/pdf/2402.02750v2#page=5), [KVQuant, Appendix R](https://arxiv.org/pdf/2401.18079v6#page=25), [QServe, §5.3](https://arxiv.org/pdf/2405.04532v3#page=10), [MILLION, §III](https://arxiv.org/pdf/2504.03661v2#page=4) and [DiffKV, §6.2](https://arxiv.org/pdf/2412.03131v3#page=9).

Consider the difference between KVQuant and MILLION. KVQuant's shared lookup table supplies a reconstructed scalar, which still needs to participate in the multiplication. MILLION's key lookup supplies a dot product for an entire subvector, computed once per query and reused for all tokens with that code. With $M$ subspaces, $J$ centroids per subspace and dimension $d$, building the key table costs approximately $2Jd$ floating-point operations per query, followed by $TM$ lookups and about $T(M-1)$ additions. Dense key scoring costs roughly $2Td$ floating-point operations. For $d=128$, $M=64$, $J=256$ and $T=32{,}768$, the table requires 65,536 FLOPs followed by about 2.10 million lookups, compared with about 8.39 million FLOPs for dense scoring. The lookup traffic, locality and reduction costs determine the realized speedup. At short sequences, the table is rebuilt each step and has fewer opportunities to be reused. Value reconstruction still has to run in both cases.

### What do the published measurements tell us?

Four experiments expose the cost of the read path at different levels. Here the denominator is the baseline stated by each paper.

| Paper | Workload | Comparison | Result |
|---|---|---|---|
| KVQuant | A6000, 16K, one value product | FP16 vs NUQ4 with 1% outliers | 203.7 → 124.5 µs, including packing |
| QServe | A100, 1,024 positions, decode attention | KV8 vs naive KV4 vs optimized KV4 | 0.42 → 0.48 → 0.28 ms |
| MILLION | A40, 8K prompt, end-to-end TPOT | KIVI-4 vs KVQuant-4 vs MILLION-4 | 47.86 vs 74.90 vs 38.34 ms |
| DiffKV | L40, decode attention | FP16 vLLM vs K8V8 | 1.7× kernel speedup, versus 2× ideal payload reduction |

Sources are the authors' reported results in [KVQuant, Table 22](https://arxiv.org/pdf/2401.18079v6#page=26), [QServe, Table 1](https://arxiv.org/pdf/2405.04532v3#page=10), [MILLION, Table IV](https://arxiv.org/pdf/2504.03661v2#page=6) and [DiffKV, Figure 15 and §7.3](https://arxiv.org/pdf/2412.03131v3#page=13).

KVQuant's sparse product alone takes 58.2 µs in that example. QServe recovers 0.20 ms by changing the KV4 implementation while preserving its nominal precision. DiffKV attributes part of the gap between its 1.7× measured kernel speedup and the 2× ideal to metadata reads and dequantization. MILLION's TPOT comparison covers the entire decoder, including cache updates and linear layers. KIVI's own Figure 5 similarly measures throughput as the supported batch size changes, so its 2.35–3.47× result cannot be converted into a per-element decoding cost.

The choice also changes quality at the same nominal precision. In MILLION's evaluation on Llama-2-7B, four-bit KVQuant scores 6.99 perplexity on WikiText-2, adding 1% outliers improves it to 5.14, and four-bit MILLION scores 5.21. The FP16 reference is 5.12. Here the sparse correction brings KVQuant slightly closer to the FP16 reference, while the PQ representation reaches a similar perplexity through shared centroids. [MILLION, Table II](https://arxiv.org/pdf/2504.03661v2#page=5).

On long reasoning tasks, the cost of a wrong precision assignment can be much greater. DiffKV reports the following results on QwQ-32B. The scores are percentages, and the final column is DiffKV's reported KV usage as a percentage of FP16.

| Task | FP16 | Uniform INT4 | KIVI-2 | DiffKV | DiffKV KV usage |
|---|---:|---:|---:|---:|---:|
| MATH | 90.6 | 87.3 | 80.6 | 90.6 | 26.8% |
| GPQA | 62.1 | 57.8 | 2.6 | 63.2 | 27.6% |
| AIME24 | 75.5 | 64.3 | 10.0 | 75.3 | 27.8% |

This is a different quality regime from a perplexity test. For this model, the authors' mixed-precision strategy spends the cache budget unevenly and keeps the original scores close to FP16. The reported cache usage varies with the task. [DiffKV, Table 3](https://arxiv.org/pdf/2412.03131v3#page=13).

For a fixed-batch service, let $f$ be the fraction of a baseline decode step spent in attention, $S$ the attention speedup, and $u$ any additional cache-update time as a fraction of baseline step latency. Holding the rest of the model constant gives

$$
S_{\rm step}=
\frac{1}{(1-f)+f/S+u}.
$$

For example, even a 1.5× attention speedup yields only about 1.15× step speedup if attention accounts for 40% of the baseline and cache updates add no extra latency. Larger admitted batches can produce substantially different service throughput, as DiffKV demonstrates.

To compare the five methods in a new GPU implementation, I would exercise the native cache write and read path, sweep sequence length and batch size, and measure four quantities together: effective bytes per retained token, DRAM traffic per decode step, attention-kernel latency including its reconstruction work, and end-to-end TPOT. Instruction mix, memory stalls, register occupancy and achieved bandwidth would help explain any gap between the storage ratio and the observed kernel speedup. Repeating the measurements at the same retrieval or reasoning quality target would show how much speed each format buys at that quality.

## Would I admit the contract?

I’d start with KIVI’s two-bit layout for the two-turn request. Its estimated peak of 804.93 MiB leaves **219.07 MiB** for page rounding, reserved buffers and any temporary allocations charged to this request. One extra FP16 copy of a layer’s 32K history takes 128 MiB. If two such copies overlap with the packed cache, the request exceeds its budget.

I’d check the high-water mark during prefill, a buffer flush and the longest allowed decode. In a paged server I’d count the blocks reserved in the KV pool and the temporary bytes outside it. A pool that was allocated at startup can fill up without any change in process-level GPU memory. If the reservation fits and the model passes the retrieval test, I’d admit the request.

For a single question, keeping 4,096 selected FP16 rows also deserves a look. With another 1,024 FP16 rows for generation, that would take 640 MiB after selection. The second turn changes the choice because any row dropped during prefill is unavailable to a new query.

What would make me reject two bits even if the request fits? In [KIVI, Table 8](https://arxiv.org/pdf/2402.02750v2#page=14), the Llama-3-8B-Instruct LongBench average moves from 45.21 to 44.37, but the code completion score on LCC falls from 57.00 to 50.84. Four bits brings LCC back to 57.36. An average across tasks would tell a code completion service very little about the loss its users would see.

For the contract, I’d ask for the delivery date and then the late fee in the same session. I’d run the same pair with FP16, check both answers against the clauses and record any prefix recomputation on the second turn. If the server has to reread the document, the reader pays for that work while waiting for the first word of the second answer.

## Technical appendices

### Peak live bytes during generation

Let $f$ be the floating-point width, $r$ the code width, and $m$ the metadata bits per group of $G$ elements. Each packed element costs $\beta=r+m/G$ bits on average. Our KIVI example uses $f=16$, $r=2$, $m=32$ and $G=32$, so $\beta=3$.

Immediately after an append and any resulting flush, the FP16 row counts are $r_K=T\bmod R$ and $r_V=\min(T,R)$. Count all rows as packed, then restore the extra bits for the floating-point rows.

$$
M(T)=\frac{L H_{KV} d}{8}
\left[2T\beta+(r_K+r_V)(f-\beta)\right].
$$

For these dimensions, this short calculation reproduces the numbers in the admission decision.

```python
def live_mib(t):
    fp_rows = t % 128 + min(t, 128)
    bits = 32 * 8 * 128 * (2 * t * 3 + fp_rows * 13)
    return bits / 8 / 2**20

prompt = 32_768
end = prompt + 1_024
peak = max(range(prompt, end + 1), key=live_mib)
print(peak, live_mib(peak))  # 33791 804.92578125
```

An allocator may reserve both residual buffers at full capacity. If it also allocates the destination of a flush before releasing its source, their lifetimes overlap. To budget physical pages, round each independently allocated region up to its page size before summing. Two half-empty pages in separate pools still consume two pages.

[KIVI, Figure 5](https://arxiv.org/pdf/2402.02750v2#page=8) measures peak memory including model weights and throughput on an 80 GB A100 with Llama-2-7B. The ShareGPT-derived workload averages 161 input and 338 output tokens. The paper reports a 2.6× reduction in peak memory, up to 4× the batch size and 2.35–3.47× the throughput. The 81.25% saving from $1-3/16$ applies only to our packed region. Weights and FP16 tails explain why a whole-device measurement answers a different question.

### How key and value errors reach the output

Fix the query. Write $\hat p_i$ for the probabilities after key quantization and $\hat v_i=v_i+\delta v_i$ for the reconstructed values. Add and subtract $\sum_i\hat p_i v_i$ to separate the two effects exactly.

$$
\hat o-o
=\sum_i(\hat p_i-p_i)v_i+\sum_i\hat p_i\,\delta v_i.
$$

Both probability vectors sum to one, so replacing $v_i$ by $v_i-o$ in the first term leaves it unchanged. Moving probability between identical values has no effect on the output.

For a small key error $\delta k_i$, let $\delta s_i=q^\top\delta k_i/\sqrt d$. The softmax differential gives $\delta p_i\approx p_i(\delta s_i-\sum_j p_j\delta s_j)$. Keeping first-order terms gives

$$
\delta o\approx
\sum_i p_i(v_i-o)\frac{q^\top\delta k_i}{\sqrt d}
+\sum_i p_i\,\delta v_i.
$$

A key error orthogonal to this query leaves the score unchanged. A value error contributes in proportion to the weight on its row. The next query can be sensitive to an entirely different direction.

### The cost of deleting one row

Remove position $j$ and hold the other scores and values fixed. If $p_j<1$, the remaining probabilities must each be divided by $1-p_j$. The new output and the change are

$$
\begin{aligned}
o_{\rm keep}&=\frac{o-p_jv_j}{1-p_j},\\
o_{\rm keep}-o&=\frac{p_j}{1-p_j}(o-v_j).
\end{aligned}
$$

A frequently attended row can be cheap to remove when its value is close to the weighted average of the others. An attention score alone gives no estimate of that distance. This is one reason the same eviction budget can work well for repeated boilerplate and poorly for a single amendment.

### Combining attention over two regions

Suppose the historical region has 100 rows, all with scalar value 0. The recent region has one row with value 1. All scores are equal. Independent softmaxes give local outputs 0 and 1. Adding them gives 1, averaging gives 0.5, and the correct answer is $1/101$.

For a region $A$, retain its maximum score, normalization sum and unnormalized weighted sum.

$$
\begin{aligned}
m_A&=\max_{i\in A}s_i,\\
\ell_A&=\sum_{i\in A}e^{s_i-m_A},\\
u_A&=\sum_{i\in A}e^{s_i-m_A}v_i.
\end{aligned}
$$

Compute the same quantities for $B$. Take $m=\max(m_A,m_B)$ and set $w_A=e^{m_A-m}$ and $w_B=e^{m_B-m}$. The merged output is

$$
o=\frac{w_Au_A+w_Bu_B}{w_A\ell_A+w_B\ell_B}.
$$

The two weights put the partial sums on the same exponential scale. This lets MILLION process the recent buffer while using a different kernel for the indexed history. In the KIVI example the probabilities already share a global denominator before the split for V, so its two weighted sums can be added directly.

[^units]: Here 1K means 1,024 tokens. A KiB, MiB and GiB contain $2^{10}$, $2^{20}$ and $2^{30}$ bytes. The 1 GiB budget covers the prompt and the first generation. A follow-up consumes a separate allocation for its new tokens. The example assumes a model that supports the full sequence, one copy of each KV head, no shared prefix and no sliding window. Reserving 1,024 cache appends covers the case where the last output token also enters the history for a subsequent turn.
[^constant]: A constant group can store the common value and use zero codes. The formula assumes a nonzero range. The minimum $a$ is a floating-point offset. The integer zero point $z$ in the unpacking example uses code units, giving $\hat x=(u-z)\Delta$.
[^timing]: Segment lengths use the component times in Table 22. Labels use its reported totals. For V at 2K and 16K the components sum to 22.0 and 124.3 microseconds, while the totals are 22.1 and 124.5.
[^fp16]: FP16 has ten explicit fraction bits. In this interval the least significant bit has weight $2^{10-10}=1$. The example illustrates how the encoding works. The operation counts in §5.3 are the authors’ estimates for their kernel.
[^pq]: [MILLION, page 5, footnote 2](https://arxiv.org/pdf/2504.03661v2#page=5) lists two configurations in an order inconsistent with the stated bit widths. With 128 dimensions and one $b$-bit index per subspace, $(M,b)=(64,8)$ gives $64\times8/128=4$ bits per element and $(32,12)$ gives three. The storage example uses that arithmetic. The timing and quality results use the paper’s row labels.
