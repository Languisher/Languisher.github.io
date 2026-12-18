---
title: "From FlashAttention to FlashInfer: scratch to expert"
content_lang: en
date: '2026-12-16'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-Attention
categories:
- ai-infra
show_toc: true
abbrlink: flashattention-to-flashinfer
description: From the weighted sum in a single attention head to tiled GPU kernels, KV cache reuse, and scheduling in FlashInfer.
---

## The thesis

The equation for scaled dot-product attention has barely changed since 2017. The cost of evaluating it has. On an A100, writing out the attention scores can cost more than computing them. On a B200, evaluating one exponential per score can take as many cycles as both matrix products combined.

The bottleneck also changes without a hardware upgrade. Processing an 8,192-token prompt gives one attention head 8,192 queries. At the next decoding step, the same head has one new query against almost exactly the same keys and values.

That is the thread connecting FlashAttention and FlashInfer. **What was the bottleneck, and what did the implementation change?**

## Standard attention

Consider one head of [scaled dot-product self-attention](https://arxiv.org/pdf/1706.03762#page=4). For a sequence of $N$ tokens, let $X$ contain one hidden state per row. Three learned projections produce queries, keys, and values.

```math
Q=XW_Q,\quad K=XW_K,\quad V=XW_V.
```

Take $Q,K,V\in\mathbb{R}^{N\times d}$, where $d$ is the head dimension. With no mask or dropout, the forward pass is

```math
\begin{aligned}
S &= QK^\top/\sqrt d,\\
P &= \operatorname{softmax}_{\mathrm{row}}(S),\\
O &= PV.
\end{aligned}
```

Entry $s_{ij}$ is the scaled dot product of query $q_i$ and key $k_j$. The factor $1/\sqrt d$ keeps the score variance at one when the components are independent, centered, and have unit variance. Softmax normalizes each row over the keys, so $\sum_j p_{ij}=1$. Row $i$ of $O$ is the resulting weighted sum of the value vectors.

```math
\begin{aligned}
o_i &= \sum_{j=1}^N p_{ij}v_j \\[3pt]
    &= \frac{\sum_{j=1}^N e^{s_{ij}}v_j}
             {\sum_{j=1}^N e^{s_{ij}}}.
\end{aligned}
```

A multi-head layer concatenates the heads' outputs and applies an output projection. The attention kernel we will analyze starts with $Q,K,V$ and ends at $O$.

The matrix formulation suggests computing every probability before multiplying by $V$. Yet each output row depends on just two sums, a vector numerator and a scalar denominator. **Do we ever need to store the probabilities themselves?**

## The cost of standard attention

Counting a multiply-add as two floating-point operations (FLOPs), $QK^\top$ costs about $2N^2d$ FLOPs. The second product, $PV$, computes $Nd$ dot products of length $N$, another $2N^2d$. Together they cost about $4N^2d$ FLOPs per head, excluding scaling and softmax.

For the same 8,192 tokens with $d=128$, the two products cost 34.36 GFLOPs. With two bytes per element, the intermediate matrices are each 64 times the size of the output.

| Array | Shape per head | Size |
| --- | --- | ---: |
| Each of $Q,K,V,O$ | 8,192 × 128 | 2 MiB |
| Scores $S$ | 8,192 × 8,192 | 128 MiB |
| Probabilities $P$ | 8,192 × 8,192 | 128 MiB |

A direct GPU implementation launches three kernels. Each kernel writes its result to global memory, where the next kernel can read it.

| Kernel | Reads | Writes |
| --- | --- | --- |
| Score product | $Q$ and $K$ | $S$ |
| Row-wise softmax | $S$ | $P$ |
| Weighted sum | $P$ and $V$ | $O$ |

The two intermediates contain **256 MiB** of data. Each crosses a kernel boundary once, incurring a write and a read. That makes **512 MiB** of logical traffic per head. Reusing the same buffer for $S$ and $P$ can reduce peak allocation while leaving all four transfers in place.

Count one read of each input and one write of $O$ as well. With $b$ bytes per element, the total in this model is $b(4Nd+4N^2)$ bytes, or **520 MiB** here. Dividing the matrix FLOPs by those bytes gives an arithmetic intensity of about **63 FLOPs per byte**. Caches and repeated loads can change the traffic that actually reaches high-bandwidth memory (HBM).

### Why the round trips matter

The [original FlashAttention paper, §2.1](https://arxiv.org/pdf/2205.14135v2) gives an example from NVIDIA's A100. The GPU has 40 to 80 GB of HBM with 1.5 to 2.0 TB/s of bandwidth. Each of its 108 streaming multiprocessors has only 192 KB of on-chip SRAM. The authors estimate about 19 TB/s of aggregate on-chip bandwidth.

At 2 TB/s, moving 512 MiB through HBM alone would take about 268 µs. At the A100's [dense FP16 peak of 312 TFLOP/s](https://crfm.stanford.edu/2023/07/17/flash2.html), the two products would take about 110 µs. These are separate estimates at peak rates. They explain why eliminating the round trips is worth pursuing even if the kernel still computes every dot product.

The challenge is to keep intermediate results close to the units that consume them. Six terms describe how an NVIDIA GPU organizes that work.

| Term | Role in attention |
| --- | --- |
| High-bandwidth memory (HBM) | Main device memory that holds the input and output matrices. |
| Streaming multiprocessor (SM) | A processor on the GPU that runs groups of threads. |
| Thread block (CTA) | A cooperative thread array scheduled on one SM. |
| Shared memory | On-chip storage where threads in a block can exchange data. Each thread also has its own registers. |
| Warp | A group of 32 threads within a block. |
| Tensor core | Hardware that accelerates the matrix products in attention. |

> **Experiment E1 · GPU test plan**
>
> Use one sequence per batch, with eight heads and $d=64$. Sweep sequence lengths from 512 to 32,768 as memory permits. Compare the three separate kernels with a fused kernel that combines the steps without storing both full intermediate matrices. Disable dropout and gradient tracking. Record latency, peak allocated bytes above the input baseline, and any allocation failures. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) can dispatch to multiple backends. Verify which kernel actually ran.

A 128 × 128 tile of two-byte scores occupies just 32 KiB. We can compute that tile on chip, but its columns cover only 128 of the 8,192 keys. Softmax needs the entire row's denominator. **What can we keep from the first tile that will let us discard its scores?**

## FlashAttention-1 (2022): never write the full score matrix

Return to the [row formula](#standard-attention). Each tile contributes a vector to the numerator and a scalar to the denominator. Both contributions can be accumulated as soon as the scores are available. The difficulty is that a direct sum of exponentials can overflow, and the largest score in the row may appear in the very last tile.

### Tiling and online softmax

Subtracting a common offset from every score multiplies both sums by the same factor, leaving their ratio unchanged. Following [Zihao Ye's derivation](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf), fix one query and drop its row index. Let $I$ be a nonempty set of visible positions with finite scores. Subtract the largest score before exponentiating. Now none of the shifted exponentials exceeds one.

```math
\begin{aligned}
m_I &= \max_{j\in I}s_j, \\
\ell_I &= \sum_{j\in I} e^{s_j-m_I}, \\
u_I &= \sum_{j\in I} e^{s_j-m_I}v_j, \qquad o_I=u_I/\ell_I.
\end{aligned}
```

The maximum $m_I$ and normalizer $\ell_I$ are scalars. The numerator $u_I$ is a vector with $d$ entries. Carrying that vector is what lets us discard the scores. If a caller asked for the whole probability matrix, this summary would be insufficient.

### Why the partial sums need rescaling

Two tiles can have identical local softmax weights and contribute very different amounts to the final result. Consider four scores whose exponentials are $1,2,4,8$, with scalar values for clarity.

| Tile | Scores | Values | Shifted exponentials |
| --- | --- | --- | --- |
| A | $0,\ln 2$ | 2, 4 | ½, 1 |
| B | $\ln 4,\ln 8$ | 6, 8 | ½, 1 |

Tile A has $\ell_A=1.5$ and $u_A=5$. Tile B has $\ell_B=1.5$ and $u_B=11$. Adding the two numerators and dividing by the sum of the two denominators would give $16/3$. That calculation gives both tiles equal weight, even though B has four times as much unnormalized weight.

To express A in B's units, multiply **both** of A's sums by $e^{\ln 2-\ln 8}=1/4$. The combined output is

```math
\begin{aligned}
\frac{5/4+11}{1.5/4+1.5}
&=\frac{98}{15}\\[4pt]
&=\frac{2+8+24+64}{1+2+4+8}.
\end{aligned}
```

The last fraction multiplies each original weight by its value directly. The first fraction needs only the two summaries. For any two disjoint tiles of the same query, the general rule is

```math
\begin{aligned}
m &= \max(m_A,m_B), \\
a &= e^{m_A-m}, \qquad b=e^{m_B-m}, \\
\ell &= a\ell_A+b\ell_B, \\
u &= au_A+bu_B.
\end{aligned}
```

Every term from A now has the factor $e^{s_j-m_A}e^{m_A-m}=e^{s_j-m}$. The same identity holds for B. Repeating this step gives [online softmax](/blog/llm-infra/online-softmax/) with a weighted sum. A mask excludes selected positions from the sum. A fully masked tile contributes nothing and can be skipped. If the entire row is masked, the denominator is zero and the implementation needs an explicit convention.

### What the first kernel actually stores

Algorithm 1 in [the original FlashAttention paper (2022, arXiv v2)](https://arxiv.org/pdf/2205.14135v2) takes a block of keys and values and visits the query blocks in turn. It forms the score tile on chip, updates each row, and discards the tile. The algorithm stores the normalized output $o$ along with $m$ and $\ell$. It reads and writes that partial state in HBM between visits. To recover the numerator, multiply $o$ by $\ell$.

This choice keeps the state small, but each visit to a query block reloads the partial output, converts it back to a numerator, and normalizes it again. Those operations will matter once the full matrices are gone.

The same trade-off extends to training. Backpropagation needs the probabilities again. Given the inputs and saved row statistics, the backward kernel can reconstruct each probability tile on demand, trading extra arithmetic for the space that would otherwise hold all of $P$.

The original paper separates three costs in Theorems 1 and 2 and Proposition 3.

- Dense attention still takes $\Theta(N^2d)$ arithmetic work.
- The forward algorithm needs $O(N)$ extra storage beyond inputs and output in the paper's model.
- With fast memory of $M$ scalar entries and $d\le M\le Nd$, the paper counts $\Theta(Nd+N^2)$ HBM accesses for its standard implementation and $\Theta(N^2d^2/M)$ for Algorithm 1. The advantage in the quadratic term grows when $M$ is large relative to $d^2$. The lower bound rules out an asymptotic improvement across the *entire* stated range of $M$.

How much of that saving reaches the model? Figure 1 reports up to a 7.6× speedup for the GPT-2 attention computation. For GPT-2 small at 1K context on eight A100s, Table 4 reports a drop from 4.7 to 2.7 training days relative to Megatron-LM. The other layers limit the end-to-end speedup to about 1.7× in that experiment.

### What happens if we skip the rescaling?

The [CPU examples](Attachments/flashattention-to-flashinfer/attention_checks.py) use NumPy and start with a fresh seed of zero for each experiment. Run `python3 attention_checks.py` to reproduce the four checks in this article. These examples ran on an arm64 CPU with Python 3.9.6 and NumPy 2.0.2. The GPU measurements throughout come from the cited papers and project reports. FP64 and FP32 refer to 64-bit and 32-bit floating-point arithmetic.

**CPU check E2** starts after the score product. Its 64 rows each contain 4,096 Gaussian scores with standard deviation 3. Each value has 64 components. The reference forms the full softmax in FP64. The last column changes the running maximum but leaves the old sums in their previous units. Entries are maximum absolute output errors.

| Keys per tile | FP64 | FP32 | FP64 without rescaling |
| ---: | ---: | ---: | ---: |
| 16 | 6.22e−15 | 8.17e−7 | 1.70 |
| 128 | 5.11e−15 | 8.95e−7 | 1.71 |
| 1,024 | 6.77e−15 | 1.80e−6 | 1.57 |
| 4,096 | 8.99e−15 | 2.89e−6 | 8.99e−15 |

The last row is a useful control. With one tile there are no old sums to convert, so the broken update passes. A test that fits the whole row in one tile would miss the bug.

## FlashAttention-2 (2023): fill the GPU

Eliminating $S$ and $P$ still left a large gap to peak throughput. [Tri Dao reports](https://crfm.stanford.edu/2023/07/17/flash2.html) that FA1 reached 25% to 40% of the theoretical maximum, with up to 124 TFLOP/s on A100. Two features of the original algorithm help explain the gap. It repeatedly normalizes partial outputs, and its original GPU mapping exposes little parallelism when the batch is small.

FlashAttention-2 (FA2) reverses the forward loops. Instead of taking one KV tile through every block of queries, a CTA keeps a query tile on chip and scans the KV tiles. It owns those output rows for the entire scan. That makes it practical to keep the unnormalized numerator $u$ in registers and write the final result once.

For one running row and a new tile $T$, compute the new maximum $m'$ first. Form the new weights relative to that maximum immediately.

```math
\begin{aligned}
m' &= \max(m,\max_{j\in T}s_j), \qquad r=e^{m-m'},\\
w_j &= e^{s_j-m'},\\
\ell' &= r\ell+\sum_{j\in T}w_j,\\
u' &= ru+\sum_{j\in T}w_jv_j.
\end{aligned}
```

The factor $r$ still rescales the old numerator and denominator whenever the maximum rises. What disappears is the division after every tile. Algorithm 1 in [FlashAttention-2 (2023, arXiv v1), §3.1](https://arxiv.org/pdf/2307.08691v1) divides once at the end and saves the log-sum-exp $L=m+\ln\ell$ for backward.

Why does a division per tile matter when the two matrix products dominate the FLOP count? The A100 can sustain at most 312 TFLOP/s for dense FP16 or BF16 matrix products on tensor cores, versus 19.5 TFLOP/s for ordinary FP32 arithmetic. That 16-fold gap makes even a small amount of work outside the products worth examining. The actual cost depends on the instruction and how much of it can overlap with the products.

### Two levels of parallelism

In FA1's original forward mapping, as described in FA2 §3.2, each sequence and head gets one CTA. A batch of one sequence with 16 heads gives just 16 CTAs for an A100 with 108 SMs. Now take our 8,192-token sequence and split the queries into tiles of 128 rows. Each head offers 8,192 / 128 = 64 independent tiles. With 16 heads, FA2 can schedule 1,024 CTAs. How many can run at once still depends on register and shared-memory use.

Within each CTA, several warps work on the same tile. If two warps contribute to the same output row, they have to combine their partial sums. This operation is called a reduction. Figure 3 in §3.3 compares two ways for four warps to divide the forward pass.

| Partition | Each warp computes | Work left to combine |
| --- | --- | --- |
| Split K/V | A contribution to every query row | Reduce partial outputs across warps |
| Split Q | Complete outputs for its own rows using the common K/V tile | Each warp can write its rows directly |

Splitting Q across warps removes the cross-warp output reduction. The warps still coordinate access to the shared KV tile. A causal mask changes how many such tiles each CTA visits. Query $i$ sees only keys $j\le i$, so both generations can skip tiles entirely above the diagonal. Tiles crossing the diagonal still need a mask.

In §4 the authors report up to 230 TFLOP/s in the A100 forward benchmark, about 73% of peak. Their GPT-style training result of 225 TFLOP/s per GPU measures a different workload.

> **Experiment E3 · GPU test plan**
>
> Compare an 8,192-square FP16 matrix product with FP32 elementwise exponentiation and row maxima over the same number of input elements. Report FLOP/s for the product and elements/s plus effective bandwidth for the others. Standalone kernels include memory traffic. Their ratio cannot isolate instruction cost inside fused attention.

> **Experiment E4 · GPU test plan**
>
> Hold $BN=16{,}384$ tokens per batch, with $B$ sequences, $H=16$ heads, and $d=128$. Sweep $N$ from 512 to 16,384. Count $4BHN^2d$ useful matrix FLOPs for full attention and $2BHN(N+1)d$ for causal attention. Report both elapsed time and useful throughput. Diagonal tiles can execute masked work that this count omits.

Splitting the query rows gives the GPU more independent blocks. Inside each block, however, the same dependency remains. The first matrix product produces the scores, softmax converts them to weights, and only then can the second product consume them. Faster matrix hardware makes the time between the two products increasingly important.

## FlashAttention-3 (2024): overlap work on Hopper

On the H100, FA2 reached about [35% of peak throughput](https://tridao.me/blog/2024/flash3/). To see why softmax deserves attention on Hopper, count the work **per score**. The two products together cost $4d$ FLOPs per query–key pair. At $d=128$, that is 512 matrix FLOPs for just one exponential.

The H100 SXM5 peaks at 989 TFLOP/s for dense FP16 matrix products. At the clock rate used for that figure, its special-function units can evaluate about 3.9 trillion base-two exponentials per second. At those rates, the ratio of the two execution times is

```math
\frac{t_{\exp}}{t_{\mathrm{matmul}}}
\approx \frac{989}{512 \times 3.9}
\approx 0.50.
```

Even before counting row maxima and sums, the exponentials alone could take half as long as both products together. The two operations use different hardware. Can we keep the tensor cores busy while the special-function units work?

The product with $V_t$ must wait for tile $t$'s shifted exponential weights. But $QK_{t+1}^\top$ depends only on the queries and the next key tile. FlashAttention-3 (FA3) issues that product while the current tile is still in softmax.

[FlashAttention-3 (2024, arXiv v2), §§3.1 and 3.2](https://arxiv.org/pdf/2407.08608v2) exploits that independence at three levels on the H100.

1. **Move the next tile early.** Producer warps issue copies through Hopper's Tensor Memory Accelerator (TMA) into a circular buffer in shared memory. Consumer warps wait for a ready tile and release the buffer slot after use.
2. **Alternate query tiles.** A warpgroup consists of four warps. Hopper's asynchronous warpgroup matrix multiply-accumulate instruction, WGMMA, lets one group use the tensor cores while another group evaluates softmax. The groups synchronize to alternate roles.
3. **Pipeline consecutive key tiles.** Within a consumer group, issue the next score product before finishing the current softmax. The extra live tile costs registers. A deeper pipeline can cost more than the waiting time it saves.

Figures 1 and 2 illustrate the overlap across warpgroups and across consecutive tiles. Table 2 tests the two mechanisms separately on non-causal FP16 attention with batch size 4, sequence length 8,448, 16 heads, and $d=128$.

| FA3 configuration | Latency | Throughput |
| --- | ---: | ---: |
| Both mechanisms enabled | 3.538 ms | 661 TFLOP/s |
| Without the matrix–softmax pipeline | 4.021 ms | 582 TFLOP/s |
| Without warp specialization | 4.105 ms | 570 TFLOP/s |

Each ablation keeps the other mechanism enabled. The two slowdowns therefore describe separate changes to the complete kernel.

In the same preprint, §4.1 reports FP16 forward speedups of 1.5× to 2.0× over FA2 on an H100 SXM5, with a peak of 740 TFLOP/s. The benchmark varies sequence length while holding total tokens per batch at 16K. With fewer sequences per batch, each sequence gets longer.

### What changes in FP8?

Overlapping instructions changes the schedule. Rounding the operands to an eight-bit floating-point format (FP8) also changes their values. If one large outlier sets a scale for an entire tensor, many small entries lose precision. FA3 uses a separate scale per block and spreads outliers across features before quantization.

For the latter step, apply the same orthogonal transform $R$ to the queries and keys. FA3 uses random signs and a normalized Hadamard transform. Before rounding,

```math
(QR)(KR)^\top = QRR^\top K^\top = QK^\top.
```

The rotation preserves the scores in exact arithmetic. Quantization breaks that identity. On the synthetic outlier distribution in §4.3, Table 3 gives an FP8 root mean square error of 0.024 for the per-tensor baseline and 0.0091 for FA3. This test measures numerical error in attention outputs. Model quality would require a separate evaluation.

> **Experiment E5 · GPU test plan**
>
> Repeat E4 with verified FA2 and FA3 entry points on the same Hopper GPU. Compare identical inputs and report the ratio at $N=8{,}192$ alongside the full sweep. Kernel-to-kernel timing includes all implementation differences. Isolating overlap requires an ablation like FA3 Table 2.

The H100 estimate also explains the limit of overlap. Double matrix throughput while holding exponential throughput fixed, and the ratio above rises from one half to one. The exponentials now occupy the entire interval available to hide them.

## FlashAttention-4 (2026): when matrix products get faster

[Blackwell changes the balance](https://tridao.me/blog/2026/flash4/) in much the same way. From H100 to B200, peak BF16 matrix throughput more than doubled, while the exponential throughput per SM per cycle stayed at 16. FlashAttention-4 (FA4) compares the demands of each operation on a single B200 SM.

Suppose a score tile has 128 rows and 128 columns, and the head dimension is 128. Each of the two forward matrix products costs roughly $2\cdot128^3$ floating-point operations. At 8,192 operations per SM per cycle, the two together need at least 1,024 cycles. The tile also has 16,384 scores. At 16 exponentials per SM per cycle, the special-function units also need **1,024 cycles**.

![Estimated cycles per tile on Blackwell. Exponentials tie matrix work in forward. Shared memory leads in the single-CTA backward pass.](Attachments/flashattention-to-flashinfer/blackwell.svg)

These are resource estimates from [FlashAttention-4 (2026, arXiv v1)](https://arxiv.org/pdf/2603.05451v1), Tables 1 and 3. The bars can overlap in time. Adding them would overcount an ideal pipeline, while taking the maximum ignores dependencies and overhead. Even perfect overlap would leave forward constrained by exponential throughput if the matrix hardware alone got faster.

### How the forward pass divides the work

Blackwell matrix instructions can write accumulators asynchronously to tensor memory (TMEM). FA4 keeps two query tiles in flight. Two warpgroups handle softmax, a third applies corrections to the output, and a fourth drives matrix operations and loads. Moving corrections away from the softmax warps lets those warps prepare weights for the next product sooner.

This schedule overlaps the work, but the special-function units still have 16,384 exponentials to evaluate. FA4 shifts a tuned fraction of them, typically 10% to 25% of a row, to ordinary floating-point units. First express the shifted score $z$ in base two, with $x=z\log_2 e$. Then split $x$ into integer and fractional parts.

```math
e^z=2^x=2^n\,2^f,\quad n=\lfloor x\rfloor,\quad f=x-n.
```

The integer part sets the exponent. The fractional part lives on a short interval where a cubic polynomial works well. Sending every entry through the polynomial would increase register use and leave the hardware exponential unit idle. Splitting the work lets both units contribute.

Table 2 reports a maximum relative error of 8.77e−5 for the cubic on four million inputs in $[0,1)$ against FP64. After BF16 rounding, the maximum relative error is 3.90e−3, close to the 3.89e−3 from rounding the reference itself. Similar error bounds do not imply identical bit patterns.

**CPU check E6** tests that distinction with a different polynomial. The script uses Chebyshev interpolation, FP32 evaluation, and two million inputs sampled in $[-16,0)$. It compares against NumPy's FP64 `exp2` rounded to BF16. The GPU paper uses coefficients optimized for relative error and fused multiply-add instructions.

| Degree | Maximum relative error before BF16 | Identical BF16 codes |
| ---: | ---: | ---: |
| 2 | 2.26e−3 | 80.21% |
| 3 | 9.97e−5 | 99.14% |
| 4 | 3.51e−6 | 99.97% |
| 5 | 1.79e−7 | 99.9992% |

The cubic stayed within one BF16 code of the rounded reference on this sample. That leaves thousands of inputs whose rounded values still differ.

### Why FA4 can sometimes skip a rescaling

In E2, changing the reference maximum without converting the old sums broke the result. FA4 §3.1.4 makes a different choice. When the increase is small, it **keeps the previous reference** and evaluates the new contributions relative to it too. Both sums still use the same units. The final division cancels their common scale.

The trade-off is numerical range. A shifted weight can now exceed one. For scores converted to base two, the paper describes a typical threshold of eight, corresponding to a factor of $2^8=256$. A larger increase triggers a change of reference and the associated rescaling. The threshold is a bound on a score *difference* in those units.

### Why backward needs a different optimization

The longest bar in the backward estimate is shared-memory traffic. FA4 pairs two CTAs to share operands and reduce traffic for the query gradient. In Table 3 the paired configuration covers 256 query rows and reduces the modeled shared-memory cost from 3,328 to 2,688 cycles on the table's comparison basis. The matrix cost remains 2,560 cycles.

Causal masking also creates a scheduling imbalance. The last query tiles see more keys than the first ones. FA4 starts longer tiles early while grouping work for cache locality. The scheduling experiment in §3.3 reports a 4% to 8% throughput gain for BF16 multi-head attention with $d=128$ on **H200**.

The main forward comparison in §5.1 uses **B200**. The authors report up to 1,613 TFLOP/s in BF16 and 1.1× to 1.3× the throughput of cuDNN 9.13. Figure 4 also notes that newer cuDNN implementations reached similar performance. Table 4 addresses a separate engineering cost. A single forward kernel compiled in 2.5 seconds with FA4's Python-based CuTe DSL versus 55 seconds for the FA3 C++ template in that comparison.

### What if the tensor cores use only four bits?

A [separate FP4 study (2026, arXiv v1)](https://arxiv.org/pdf/2609.04105v1), §§4.2, 4.3, 5.3 and 6.1, goes further. Its Direct-P method maps scores to low-precision codes and constructs the denominator from the represented weights. Across nine GB200 shapes with $d=128$, the fast configuration reports a 2.023× geometric mean speedup over the study's BF16 baseline, with mean relative L2 error of about 0.337 against BF16. The kernel timing excludes dynamic input quantization. The gain comes with a measurable change to the computed weights.

The B200 analysis assumed a tile with 128 query rows. During prompt processing we can fill such a tile many times over. One generation step later, a request may supply just one row. The next bottleneck follows directly from that change in shape.

## The pivot: from training to serving

So far $Q$, $K$, and $V$ have all had $N$ rows. A server caches the keys and values at each layer so that later steps need to project only the new tokens. Now $Q$ has $N_q$ rows, while $K$ and $V$ each have $N_{kv}$ rows, including the new tokens. The score matrix is rectangular.

[FlashInfer's serving analysis](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html) distinguishes three common shapes. In a **prefill** with an empty cache, every prompt token supplies a query. An **append** processes a block of new tokens against a cached prefix, as in chunked prefill or verification of a proposed continuation. Ordinary **decode** processes one new token per request.

### How many queries reuse each key?

For one query head with its own KV head, count the two matrix products and the minimum input and output traffic. Assume each element occupies $b$ bytes, each input is read once, and only the final output is written. For a full, unmasked rectangle,

```math
\begin{aligned}
F &\approx 4N_q N_{kv}d,\\
D &= 2bd(N_q+N_{kv}),\\
I &= \frac{F}{D}
   \approx \frac{2N_q N_{kv}}{b(N_q+N_{kv})}.
\end{aligned}
```

Here $F$ counts matrix FLOPs, $D$ counts bytes, and $I$ is arithmetic intensity. Reading $Q$ and writing $O$ account for $2bdN_q$ bytes. Reading $K$ and $V$ adds $2bdN_{kv}$ bytes. At two bytes per element the intensity simplifies to $N_qN_{kv}/(N_q+N_{kv})$.

Causal attention reduces the useful work. The last query sees all $N_{kv}$ keys, the previous one sees one fewer, and so on. The average is $N_{kv}-(N_q-1)/2$ visible keys per query. Substituting that average for $N_{kv}$ in $F$ while leaving $D$ unchanged gives the last column below.

| Workload | $N_q$ | $N_{kv}$ | Full | Causal |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 8,192 | 8,192 | 4,096 | 2,048 |
| Append | 128 | 8,192 | 126 | 125 |
| Decode | 1 | 8,193 | 1 | 1 |

Both intensity columns are in FLOPs per byte, rounded to the nearest integer. The append row adds 128 tokens to an 8,064-token prefix. The decode row processes the next token after the full 8,192-token prompt.

Why does the first row give 4,096 FLOPs per byte when the [three-kernel implementation](#the-cost-of-standard-attention) gave 63? The matrix work is identical. The denominator here counts just 8 MiB for $Q,K,V,O$, compared with 520 MiB including the two intermediates. This is an optimistic reuse model. A tiled kernel can reread KV blocks for different query tiles and write additional state.

For decode, even that optimistic model gives **one FLOP per byte**. At $d=128$, the first 8,192 cached positions alone supply 4 MiB of keys and values for about 4.2 million FLOPs. Batching unrelated requests exposes more work, but each request brings its own KV data. Grouped-query attention can reuse a KV head across query heads, and requests with a common prompt can reuse prefix data across requests.

### Why split the keys after FA2 split the queries?

An 8,192-token prefill offers 64 independent query tiles of 128 rows per head. Single-token decode offers just one row. If the batch and head count are small, even a very long history can leave most SMs without work.

![Prefill assigns query rows to separate CTAs. A long decode row can instead be divided into key ranges, with one final merge.](Attachments/flashattention-to-flashinfer/splits.svg)

[Flash-Decoding](https://pytorch.org/blog/flash-decoding/) divides a single row into key ranges. Separate CTAs scan those ranges in parallel, then a reduction combines their partial results. FA2 could avoid a reduction by assigning independent query rows to different warps. Here the reduction buys parallelism along the only long dimension left. Once the GPU has enough independent rows, the [extra writes and merge](/blog/llm-infra/attention/flash-decoding/) can outweigh that benefit.

Even a large batch can run short of parallel work near the end of a step. Consider 64 requests with 2,001 keys each. Now replace them with 63 requests of 128 keys and one of 120,000. Both batches contain 128,064 keys. With one worker per request per head, the longest scan grows by a factor of nearly 60. Splitting just that scan lets otherwise idle workers share the remaining work.

> **Experiment E7 · GPU test plan**
>
> Use the two 128,064-key batches above. Compare the same implementation with KV splitting enabled and disabled where supported. Keep the cache layout and precision fixed. Report skewed time divided by uniform time for each policy. A padded dense comparison measures padding as well as scheduling, so report it separately.

A split introduces a new interface between workers. Each worker can discard its scores, but returning its local output alone would lose the weight that its range should receive in the final answer.

## FlashInfer core design (2024 to 2025): four ideas

The missing weight is already in FA2's saved log-sum-exp. For a range $A$, undo the shift in the [online softmax](#tiling-and-online-softmax) denominator.

```math
\begin{aligned}
Z_A &= \sum_{j\in A}e^{s_j}=e^{m_A}\ell_A,\\
L_A &= \ln Z_A=m_A+\ln\ell_A.
\end{aligned}
```

A worker can keep $(m,\ell,u)$ locally and return only the normalized vector $o_A=u_A/\ell_A$ and the scalar $L_A$. The pair tells the next worker both the answer for this range and how much weight to give it.

For two nonempty, disjoint ranges of the same query, use a common shift $c$ to avoid exponentiating large log-sum-exp values directly.

```math
\begin{aligned}
c &= \max(L_A,L_B), \\
a &= e^{L_A-c},\qquad b=e^{L_B-c},\\
o &= \frac{a\,o_A+b\,o_B}{a+b},\\
L &= c+\ln(a+b).
\end{aligned}
```

For the four-key example, the two ranges carry masses 3 and 12. Their local outputs are $10/3$ and $22/3$. Weighting by 3 and 12 gives $98/15$ again. An unweighted average would reproduce the original mistake.

[The FlashInfer paper (2025, arXiv v2), §2.2](https://arxiv.org/pdf/2501.01005v2) calls $(o,L)$ an attention state. The formulas here use natural logarithms. A kernel interface must use a consistent log base and score scale. Every visible position must contribute exactly once, with its original score and value. Under those conditions, a chain and a tree of merges compute the same result in real arithmetic.

This algebra connects two projects that developed in parallel. FlashInfer's [cascade inference post](https://flashinfer.ai/2024/02/02/cascade-inference.html) appeared in February 2024, before FA3 and FA4. It uses the same merge to solve a second problem. Instead of splitting one long history into equal ranges, split several histories at the end of their common prefix.

Suppose two requests, Alice and Bob, share a document and have different suffixes. The server must locate each request's keys, exploit the shared prefix, select a kernel for the model's attention rule, and schedule the work as requests join and leave the batch. These are the four design choices behind FlashInfer's attention engine.

### Pages describe which keys a query can see

The server allocates KV storage in fixed-size pages. A page table maps each request's logical sequence to physical pages, which may be scattered across memory. Represent that mapping as a matrix with one row per query tile and one column per physical page. A marked entry means the tile needs that page. Lengths and masks identify the valid positions within it.

| Query | Page 7 | Page 2 | Page 9 | Page 4 |
| --- | :---: | :---: | :---: | :---: |
| Alice | shared | shared | private | |
| Bob | shared | shared | | private |

Both requests visit pages 7 and 2. Alice then reads page 9 and Bob reads page 4. The empty cell in Alice's last column simply means that Bob's private tokens were never part of her sequence.

This is the block-sparse view in [FlashInfer §3.1, Figures 2 and 3](https://arxiv.org/pdf/2501.01005v2). A loader gathers the selected data into shared memory for dense tile operations. The underlying KV vectors can be dense even when the map from queries to pages is sparse. A model that deliberately selects only its top-scoring pages makes a separate choice about the set of visible keys.

### Shared pages still produce different answers

Storing one copy of the document saves capacity. If two CTAs independently scan the same pages, they can still issue two sets of reads. FlashInfer's composable formats group the shared columns into a block with multiple query rows. A tile of the document's K and V can then serve both queries while it is on chip. Separate, narrow blocks handle the private columns.

![Two queries use the same prefix pages. Each row merges its own prefix result with its own suffix result.](Attachments/flashattention-to-flashinfer/prefix.svg)

The shared prefix has a single pair of matrices $K_p,V_p$. Its score rows, $q_AK_p^\top/\sqrt d$ and $q_BK_p^\top/\sqrt d$, generally differ. So do their normalizers and weighted sums. The kernel can reuse a load of $K_p,V_p$ while computing **one prefix state per query**.

The [v0.7.7 cascade implementation](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/cascade.py#L537-L571) passes the query tensor to each level and merges corresponding output rows and log-sum-exp values. Changing the index arrays lets the same physical pages participate in different groupings. Tiling and caching determine how many reads reach HBM.

**CPU check E8** compares three ways of computing eight query rows over 2,048 positions with $d=64$. In each of 200 trials, the first two methods partition keys into 2 to 32 random subsets. The third gives eight distinct queries a common 1,984-key prefix and private 64-key suffixes. Each trial records the largest absolute difference from full FP64 attention over the corresponding inputs.

| Merge scheme | Median error | Worst error |
| --- | ---: | ---: |
| Random subsets, sequential merge | 3.05e−16 | 6.25e−16 |
| Same subsets, pairwise tree | 3.05e−16 | 5.27e−16 |
| Shared KV, per-query prefix states | 3.89e−16 | 9.16e−16 |

The FP64 check tests whether regrouping preserves the result. To see when grouping pays for itself, compare the latencies in [FlashInfer, Appendix G.2, Table 5](https://arxiv.org/pdf/2501.01005v2). Each request has a private suffix of 128 tokens. The table gives batch size $B$, shared prefix length in tokens, and latency in microseconds for the single and grouped formats.

| B | Prefix | Single | Group | Gain |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1,024 | 46.52 | 45.17 | 1.03× |
| 16 | 32,768 | 945.67 | 217.42 | 4.35× |
| 64 | 1,024 | 130.49 | 87.86 | 1.49× |
| 64 | 32,768 | 4,090.00 | 254.54 | 16.07× |

Read down the two rows with a 32,768-token prefix. Quadrupling the batch roughly quadruples the single-format time. The grouped time rises by only 37.12 µs. A long common scan gives the kernel more work to share. With a short prompt, the private work and merge account for more of the call.

The paper's end-to-end parallel generation experiment uses different prompts and includes the rest of the model. In §4.4, at four parallel continuations, inter-token latency falls by 13.73% for Llama 3.1 8B and 17.42% for 70B. Applying the best kernel speedup to a full generation step would miss both differences.

> **Experiment E9 · GPU test plan**
>
> Hold private suffixes at 128 tokens. Compare ordinary paged decode and `MultiLevelCascadeAttentionWrapper` at batch sizes 16 and 64 with shared prefixes of 1,024, 8,192, and 32,768 tokens. Use the same physical prefix pages and distinct queries in both arms. Include the merge in the timed region.

### A just-in-time compiler for attention variants

The page table identifies the KV data. Models still differ in what they do with it. Rotary position embeddings transform queries and keys before the first product. A soft cap limits the resulting scores, also called logits. A sliding-window mask excludes distant positions before normalization. Each change enters at a different point in the same three-line computation.

The paper's §3.2 describes a just-in-time (JIT) compiler that specializes a CUDA template with transformations of the inputs, logits, mask, and output. It describes FA2-based templates through Ada and FA3-based templates for Hopper. Its one-row template uses CUDA cores. Grouping query heads or prefix-sharing rows can create a larger tile suitable for tensor cores, even during decode.

The same issue that motivated FA1 recurs here. A separate rotary embedding kernel writes transformed vectors to memory for attention to read back. Fusing the transform into attention removes that intermediate. In the StreamingLLM evaluation in §4.3, the authors report 1.6× to 3.7× the bandwidth utilization of separate kernels and a 28% to 30% latency reduction in their optimized StreamingLLM setup.

The model's score rule can be known at compile time. The lengths and page tables of the next batch become known only at runtime. FlashInfer separates the batch-specific schedule, built by `plan()`, from its execution through `run()`.

### What changes between generation steps?

Return to the batch with one 120,000-key request and 63 short requests. A server needs to decide how finely to divide the long request and where to send the pieces.

In §3.3, Algorithm 1, the planner estimates tile cost as $\alpha l_q+\beta l_{kv}$, where $l_q$ and $l_{kv}$ are the query and KV lengths. It divides the total KV length across query tiles by the number of available CTAs to set a maximum chunk length. In our example, one query tile per request and 64 CTAs give a target of $128{,}064/64=2{,}001$ keys per chunk. The 120,000-key scan becomes 60 chunks, while each short request stays intact.

The planner sorts chunks by decreasing KV length. A priority queue assigns each chunk to the CTA with the lowest estimated load so far. As in the paper's pseudocode, this example leaves out the head dimension. The number of available CTAs depends on the kernel and GPU.

In the paper's execution model, the CPU prepares the plan and copies the work lists and output indices into a GPU workspace. A plan can serve multiple layers with the same layout. During execution, split rows produce partial states for a subsequent reduction. An unsplit row can write its result directly. The `run()` call can therefore involve more than one kernel.

This separation also helps with CUDA graph replay. Listing 1 captures the layer calls using a compatible graph and buffers. A CUDA graph lets the server record a sequence of GPU operations and replay it. Before replay, the server updates the contents of the plan buffers. The captured launches can stay fixed while the indices inside those buffers change. A different shape may require a different graph or backend.

Appendix G.3, Table 6, measures the scheduler in SGLang with Llama 3.1 8B Instruct on one H100 SXM5. For inputs sampled uniformly between 4,096 and 16,384 tokens, 256 output tokens, and request rate 1, reported inter-token latency falls from 13.89 to 8.63 ms. In the ShareGPT row at request rate 16, it moves from 9.16 to 8.96 ms. Both workload and request rate change between rows, so this comparison alone cannot isolate the effect of length skew.

## FlashInfer today: beyond the attention kernel

The scheduler example shows why the kernel alone cannot determine token latency. The serving engine also chooses a cache representation, dispatches operators across devices, and samples the next token. In a mixture-of-experts (MoE) layer, for example, the router's choice of experts determines which GPUs need each token.

FlashInfer has extended its scope to several of these decisions. As of 16 December 2026, [PyPI](https://pypi.org/project/flashinfer-python/#history) lists 0.7.7 as the stable release and 0.7.8rc4 as a release candidate. The [release notes](https://flashinfer.ai/releases/) tie each feature to particular operators and hardware.

| Milestone | What changed for a serving engine |
| --- | --- |
| [v0.2, December 2024](https://flashinfer.ai/2024/12/16/flashinfer-v02-release.html) | JIT customization, a Hopper FA3 template, and multi-head latent attention (MLA) decode gave callers options for different score rules and compressed caches. |
| [June 2025](https://developer.nvidia.com/blog/run-high-performance-llm-inference-kernels-from-nvidia-using-flashinfer/) | NVIDIA described distributing TensorRT-LLM kernels through FlashInfer. A wrapper could expose implementations developed outside the original template system. |
| [v0.4.0, October 2025](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.4.0) | The release already included batch-size-invariant FA2 prefill and decode. Later work extended what had to agree across calls. |
| v0.6.14 to v0.6.16, July 2026 | CuTe DSL implementations of Gated DeltaNet and expert-parallel mixture-of-experts (MoE) support extended the work to recurrent state and communication across GPUs. |
| v0.7.0, September 2026 | The unified MoE API and Autotuner v2 separated operator selection from measuring and caching implementation choices. |
| v0.7.4 to v0.7.7, November and December 2026 | Batch-invariant support expanded across matrix products, attention, and MoE. Version 0.7.7 added coverage for FP8 and NVFP4 KV caches and CUDA graph serving on supported paths. |

### Three choices that affect a benchmark

**Representation.** A cache stored in FP8 saves bytes compared with BF16, but it carries scales and needs a kernel that understands them. MLA compresses the cached representation in the model itself. Sparse indexers select positions. Recurrent layers such as Gated DeltaNet update a state over time. The softmax merge rule above does not automatically apply to those state updates.

**Dispatch.** A wrapper's `backend="auto"` can select among compatible implementations. A separate autotuning step can measure candidates and persist a choice for a particular environment. The v0.7.0 notes describe a vLLM test of Qwen3-8B-FP8 on B200 with two-way tensor parallelism. Reusing the tuning cache on restart cut tuning time from 128 seconds to one second. Total startup fell from 410.7 to 165.3 seconds. Neither number measures steady-state token latency.

**Kernel generation.** The same release notes identify CAKE-generated MiniMax-M3 sparse attention kernels. The [CAKE paper (2026, arXiv v1), §§2.2, 3.1 and 4](https://arxiv.org/pdf/2608.12629v1) describes how an agent specifies warp roles, buffers, and synchronization. A compiler checks the schedule and ranks candidates before GPU tests. Section 5.1 explicitly describes shipping generated CUDA through FlashInfer. Its 2.05× geometric mean is for Kimi Delta Attention prefill versus FlashKDA over six BF16 shapes on B200. The release notes' 2.45× compares MiniMax-M3 kernels against a different baseline over 11 cases on B200.

### Sampling without sorting

One more operation sits between the model's output and the next decode step. Given logits over the vocabulary, a server may sample from the smallest set of highest-probability tokens whose cumulative mass reaches $p$. Sorting the vocabulary is one way to find the cutoff. [FlashInfer's sampling post](https://flashinfer.ai/2025/03/10/sampling.html) describes an alternative for top-p sampling.

With distinct probabilities, a candidate lies outside the retained set if tokens with strictly greater probability already carry at least $p$ mass. A reduction over the vocabulary can answer that question without producing a full ranking. A rejected candidate also rules out all lower probabilities. The dual-pivot method uses a second threshold to narrow the remaining search interval.

Two valid samplers can return different tokens on a single draw. The comparison should check the sampled distribution, including how ties at the cutoff are handled.

> **Experiment E10 · GPU test plan**
>
> Compare a sort-based top-p sampler with FlashInfer at $p=0.9$, vocabularies of 32K, 128K, and 256K, and batches of 1, 64, and 512. Give both paths the same input representation. In a separate correctness test, draw a million samples from a fixed distribution and compare each empirical histogram with the target. Use independent reference draws to estimate the sampling variation in total variation distance.

For sampling, different draws from the same distribution are expected. Earlier in the same generation step, however, the server may need a much stronger guarantee for a fixed attention input.

### When another request changes the last bits

Run Alice's query alone twice. With the same plan, both calls split the keys at the same positions and merge the partial results in the same order. Now add Bob's request to the batch. The planner may assign fewer CTAs to Alice and move her split points. Her query, keys, and values are unchanged. Will she get the same bits?

Floating-point addition rounds at each step. Even if every tile computes a valid state, regrouping additions can change the final bits. This gives us three separate tests.

| Property | What changes while the target input stays fixed? |
| --- | --- |
| Run-to-run determinism | Repeat the same call with the same configuration. |
| Batch invariance | Add, remove, or reorder neighboring requests. |
| Phase consistency | Compute the same logical row through full prefill, chunked prefill, or decode, with identical visible history. |

This distinction matters when a reinforcement learning system generates a sequence one token at a time and later scores it in a single training pass. A change in execution order can introduce a discrepancy even when the weights and tokens match.

The scheduler in the 2025 FlashInfer paper fixes the aggregation order for a given set of lengths. Batch invariance allows those lengths to change. Phase consistency also allows the kernel path to change. To see which part of the arithmetic each guarantee must constrain, we can vary the split points and the merge order independently.

### A controlled change of order

**CPU check E11** uses 256 rows of 8,192 scores and 128-component values, for 32,768 FP32 output elements. First, vary the number of equal ranges and merge them left to right. Then freeze the 16 partial states and simulate eight different completion orders. This second test isolates the effect of the final reduction.

| What changes | Reference for the bit comparison | Elements with different bits |
| --- | --- | ---: |
| 2, 4, 8, 16, or 32 ranges | One range | 98.20% to 98.46% |
| Arrival order determines merge order | 16 ranges in index order | 95.10% to 95.25% |
| Arrival order varies, merge waits for index order | 16 ranges in index order | 0% in all eight trials |

The largest absolute difference from a full FP64 reference was below 2.81e−7 across these runs. A high fraction of changed elements can coexist with a small numerical error. The zero in the last row has a different explanation. We reused the same partials and performed the same operations in the same order. It says nothing about whether two GPU kernels compute matching partials in the first place.

### What the GPU implementation has to fix

[FlashInfer's phase-consistency report](https://flashinfer.ai/2026/12/15/rl-ready-attention.html) describes a softmax attention implementation that cuts the sequence into chunks of 512 keys starting at position zero. Key 512, using zero-based indexing, always starts the second chunk. Cutting from the end would move the boundary every time the sequence grew.

Each chunk starts with fresh online statistics. The kernel merges chunks in index order regardless of which CTA finishes first. It also fixes the KV tile size, the reduction step of the matrix instructions, and the accumulation order within each chunk. Otherwise two kernels could agree on chunk boundaries and still round at different points.

The project calls a set of choices that fixes this arithmetic a *numerical class*. The scheduler can still change how many query rows it groups or how it assigns chunks to CTAs. A fingerprint identifies the class for comparison. The stated guarantee assumes identical inputs, class, library version, and GPU architecture. Matching attention alone cannot guarantee identical log-probabilities for a whole model.

For example, the v0.7.7 [paged decode wrapper](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/decode.py#L1516-L1539) and [paged prefill wrapper](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/prefill.py#L4288-L4306) accept `batch_invariant=True` on the constructor with `backend="auto"`. For a causal comparison, set `causal=True` in the prefill plan. Its default is false. A single-token decode uses the causal class. Fixing only the split size in the ordinary FA2 path leaves a separate problem. The kernels must also agree on the arithmetic within each chunk.

The project measured the cost on builds it labels 0.7.8, using one GPU per system on GB300 and Vera Rubin NVL4. Its main softmax comparison uses BF16 queries and KV, causal attention, head dimension 128, and 16-token pages. The published ratio is comparator latency divided by invariant-mode latency, aggregated as a geometric mean.

| Comparator | Decode | Prefill |
| --- | ---: | ---: |
| Fastest regular FlashInfer backend | 0.88× at batch 256 | 0.77× |
| vLLM batch-invariant mode in the report | 2.7× across tested batches | 3.5× |

The first row measures the cost of the guarantee. At a ratio of 0.88, the invariant path takes about $1/0.88\approx1.14$ times as long. The second row compares two ways of providing batch invariance. The tested vLLM path uses one KV split. FlashInfer keeps multiple chunks available for parallel execution.

> **Experiment E12 · GPU test plan**
>
> For the v0.7.7 example, use a supported SM100, SM103, or SM107 GPU. Fix one BF16 query with $d=128$, its position, the score scale, and the BF16 paged KV contents. Test it alone and in batches of 16 and 256. Compare the matching row across repeated calls, batch changes, and causal prefill versus decode. Check raw bits and maximum absolute error separately. Record the numerical class with `flashinfer.batch_invariant.fingerprint` for the invariant calls, and time regular and invariant modes on the same shapes.

## What each generation added

| Implementation | Bottleneck | What changed |
| --- | --- | --- |
| Naive attention | Two full intermediate matrices cross kernel boundaries | The three steps run separately. |
| FlashAttention-1 | Memory traffic | A running summary replaces the full score and probability matrices. |
| FlashAttention-2 | Too few independent blocks and extra arithmetic | Split query rows across workers and normalize once. |
| FlashAttention-3 | Time spent waiting for dependent operations | Overlap loads, matrix products, and softmax across tiles. |
| FlashAttention-4 | Exponential throughput and shared-memory bandwidth | Divide exponential work across units and reorganize data movement. |
| FlashInfer | Uneven histories and repeated reads of shared data | Group shared pages, split long histories, and merge per-query results. |

At 8,192 tokens, the three-kernel implementation moved 512 MiB of intermediate data to produce a 2 MiB output. The single-row equation showed why those transfers were optional. Once a tile has contributed its weighted sum and normalizer, its scores can be discarded. FA1 used that fact to save memory traffic. FA2 kept the sums local to a query tile. FA3 and FA4 changed how the GPU schedules the work of producing them.

During decode, the same equation answers a different question. A single query occupies just one row, but its keys can be split across workers. Several queries can also share a read of the same prefix. In both cases each worker returns an output and a log-sum-exp, and each query gets its own merge.

Floating-point arithmetic puts a limit on that freedom. When the same row must give the same bits across batches, the scheduler can still change which worker computes a chunk. It has to preserve the operations that produce and combine each partial result.
