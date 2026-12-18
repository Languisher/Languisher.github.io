---
title: Fast Matrix Multiplication on a GPU, from First Principles
content_lang: en
date: '2026-12-16'
author: Nan Lin
draft: false
tags:
- CUDA
- GPU
categories:
- cuda
- ai-infra
show_toc: true
abbrlink: fast-matrix-multiplication-on-a-gpu
description: Two threads need the same row of A. Follow the data through eight stages of a CUDA matrix multiply and see how much work a single load can do.
---

Let's write a CUDA kernel for single-precision matrix multiplication (SGEMM). Each version computes the same update.

$$
C \gets \alpha AB + \beta C.
$$

The full [BLAS interface](https://netlib.org/blas/sgemm.f) also supports transposing either input. Throughout this article, we'll use both matrices as stored.

The first kernel assigns one entry of $C$ to each thread. Pick two adjacent entries in a row. Their dot products use different columns of $B$, but both threads read the same row of $A$.

We'll start by arranging threads so the GPU can combine adjacent reads of $B$. Then we'll share tiles across a block and reuse inputs in registers. After trying wider loads and tuning tile sizes, we'll give each warp its own tile. By then a single thread can update 128 sums with just 24 values from shared memory per step.

Along the way, I'll use a bandwidth estimate to judge how much reuse we need and show how to check it in Nsight Compute.

## The cost of one matrix product

Take an $M \times K$ matrix $A$ and a $K \times N$ matrix $B$. Each entry in the $M \times N$ result comes from a dot product of length $K$. We scale that dot product by $\alpha$ and add $\beta$ times the old entry in $C$.

$$
C_{ij} \gets \alpha \sum_{k=0}^{K-1} A_{ik}B_{kj} + \beta C_{ij}.
$$

![The highlighted row and column meet at one entry of the 4 × 3 output.](Attachments/sgemm/row-column.svg)

*Diagram by [Lakeworks](https://commons.wikimedia.org/wiki/File:Matrix_multiplication_diagram_2.svg), reproduced unchanged under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).*

Here's the CPU loop with all three matrices stored in row-major order. For timing I'll use $\alpha=1$ and $\beta=0$, so we can write $C$ without reading its old contents.

```cpp
for (int i = 0; i < M; ++i)
  for (int j = 0; j < N; ++j) {
    float acc = 0;
    for (int k = 0; k < K; ++k)
      acc += A[i*K + k] * B[k*N + j];
    C[i*N + j] = alpha * acc + (beta == 0 ? 0 : beta * C[i*N + j]);
  }
```

The inner loop performs $K$ multiply-adds for each of $MN$ outputs. Counting a fused multiply-add (FMA) as two floating-point operations gives the usual GEMM count of $2MNK$ FLOPs. I'll use $M=N=K=4096$ as a running example. That's 137.44 GFLOP.

### How many bytes does the GPU read?

A single FP32 matrix takes $4096^2 \times 4$ bytes, or 64 MiB. Reading $A$ and $B$ once costs about 134 MB. Add one write of $C$ and we get 192 MiB, or 201.33 MB of total traffic. With $\beta\ne 0$, reading the old $C$ brings the total to 256 MiB.

Now count the reads in the loop. Each of the $4096^2$ dot products reads 4096 pairs of floats. That's $8MNK$ bytes, or **549.76 GB** of input alone.

The difference is reuse. Take $A_{0,0}$. It's the first number in every dot product along the top row of $C$. The loop asks for it 4096 times. How many of those requests reach DRAM depends on which threads ask together and what stays in cache.

| What we want to know | Where to look |
|---|---|
| How many values do the threads request? | Count loads in the loop, including repeats. |
| How widely do the addresses spread? | Count the 32-byte sectors that each warp instruction touches. |
| How many bytes cross the DRAM interface? | Read the GPU's DRAM counters. |

### A bandwidth budget for the kernel

Suppose our GPU can do 30 TFLOP/s of FP32 arithmetic and move 750 GB/s through DRAM. Even if the two overlap perfectly, the slower one sets a lower bound on runtime. For $F$ FLOPs and $D$ bytes of DRAM traffic, the [roofline model](../llm-infra/roofline-model.md) gives

$$
t \ge \max\left(\frac{F}{P_{\rm peak}},\frac{D}{B_{\rm DRAM}}\right).
$$

At peak throughput the arithmetic takes 4.58 ms. In that time DRAM can move $750\ \mathrm{GB/s} \times 4.58\ \mathrm{ms} \approx 3.44\ \mathrm{GB}$. That's our **bandwidth budget** for the whole product, including the write to $C$.

Equivalently, we need at least $30{,}000/750=40$ FLOPs per byte of DRAM traffic. This ratio of work to bytes is the *arithmetic intensity*.

![The higher line sets the lower bound on runtime. The two bounds meet at 3.44 GB of DRAM traffic. Both axes use logarithmic scales.](Attachments/sgemm/budget.svg)

At 10 GB on the horizontal axis, memory alone takes 13.3 ms. Move left to 1 GB and the memory time drops to 1.33 ms. The arithmetic still takes at least 4.58 ms. We'll use the crossover at 3.44 GB to judge how much reuse we need.

## How CUDA groups the work

A CUDA kernel runs on a grid of thread blocks. Each block computes a rectangle of $C$. A thread knows its position in that rectangle through `threadIdx` and the block's position in the grid through `blockIdx`.

![The upper grid contains four blocks. The enlarged block at (1, 0) contains twelve threads, each with its own local coordinates.](Attachments/CUDAIndexing.png)

Look at thread $(2,1)$ in block $(1,0)$ of the [indexing example](cuda-indexing.md). Its global coordinates are $x=1\times4+2=6$ and $y=0\times3+1=1$. Should it write $C_{6,1}$ or $C_{1,6}$? Both mappings work. The choice determines what its neighbors read.

CUDA groups threads into *warps* of 32. Within a block it numbers threads in the order `threadIdx.y * blockDim.x + threadIdx.x`, so $x$ changes fastest. In a block 32 threads wide, one warp fills a row. In a block 16 threads wide, a warp spans two rows.

A streaming multiprocessor (SM) can host several blocks. When one warp waits for data, the scheduler can issue an instruction from another warp. *Occupancy* tells us what fraction of the SM's warp slots are in use. A separate count, eligible warps, tells us how many are ready to issue.

![A block shares its input tiles. Each thread keeps a smaller patch of sums in registers.](Attachments/sgemm/reuse.png)

The matrices start in global memory. The L1 and L2 caches can satisfy repeated reads. We also get to choose what to keep close to the computation. Threads in a block can share a tile in shared memory, and each thread can keep its own inputs and partial sums in registers.

## Running the kernels

I followed the optimization sequence in Simon Boehm's [CUDA matmul worklog](https://siboehm.com/articles/22/CUDA-MMM). On his GPU, the first kernel reached 1.3% of cuBLAS throughput and the warp-tiled version reached 93.7%. For the code here, I checked the indexing on a CPU with `python3 check.py`.

[Download the kernels and benchmark](Attachments/sgemm/sgemm.zip). On a machine with an NVIDIA GPU and the CUDA Toolkit, unpack the archive and run these commands in the extracted directory.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo -Xptxas=-v bench.cu -o bench -lcublas
nvcc gpuinfo.cu -o gpuinfo
./gpuinfo
./bench 0 4096
./bench 2 35 67 39
```

The first argument to `./bench` selects a stage in the [benchmark](Attachments/sgemm/bench.cu). The rest give either one square size or $M,N,K$ separately. I like to start with a rectangle like $35\times67$ because a square hides a swap of the grid dimensions. You can follow the stages in [kernels.cuh](Attachments/sgemm/kernels.cuh). Stage 6 tunes stage 5, so eight stages use seven kernels.

### Why cuBLAS gets B first

The [cuBLAS GEMM interface](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemm) reads matrices in column-major order. Give it our row-major $A$ with the dimensions reversed and it sees $A^\mathsf{T}$.

![Two views of the same six floats. The first three words form the first row on the left and the first column on the right.](Attachments/sgemm/layout.svg)

Look at the fourth float, 4. It starts the second row on the left and the second column on the right. The same trick works for the output buffer. We want cuBLAS to write $C^\mathsf{T}$, and $(AB)^\mathsf{T}=B^\mathsf{T}A^\mathsf{T}$. That's why the call passes $B$ first and swaps $M$ and $N$.

```cpp
check_blas(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                       N, M, K, &alpha, B, N, A, K, &beta, C, N));
```

The leading dimensions $N,K,N$ are the original row strides of $B,A,C$. I use [`CUBLAS_PEDANTIC_MATH`](https://docs.nvidia.com/cuda/cublas/index.html#cublasmath-t) for the FP32 reference.

Before timing, the benchmark compares every entry against cuBLAS twice. The first run uses $(\alpha,\beta)=(0.5,3)$ to catch kernels that forget the old $C$. The second uses $(1,0)$ to check the path we're about to time. For these bounded random inputs, the test rejects nonfinite errors and absolute errors above $0.01+10^{-4}|C_{\rm ref}|$.

### What the stopwatch includes

A kernel launch returns before the GPU finishes. I put [CUDA events](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) on either side of the call in the same stream and wait for the second event. After three warm-ups on the same buffers, I take the median of 15 runs. The timer covers just the kernel.

For a median time $t$ in milliseconds, throughput is $2MNK/(10^6t)$ GFLOP/s. Divide the cuBLAS time by the kernel time and multiply by 100 to get the percentage of cuBLAS throughput.

## Stage 0. One thread per output

The CPU loop over $k$ fits in one thread. For the other two loops, I'll use the thread's $x$ coordinate for the row and $y$ for the column.

```cpp
__global__ void sgemm_naive(int M, int N, int K, float alpha,
                            const float *A, const float *B,
                            float beta, float *C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0;
    for (int k = 0; k < K; ++k)
      acc += A[row*K + k] * B[k*N + col];
    C[row*N + col] = alpha * acc
                   + (beta == 0 ? 0 : beta * C[row*N + col]);
  }
}
```

Launch $32\times32$ threads per block and round up the grid dimensions. The guard skips threads that fall outside $C$.

When I trace this loop one thread at a time, $B$ looks like the problem. The thread walks along a row of $A$ but jumps $N$ floats between reads of $B$.

Now freeze $k$ and look across the 32 threads in a warp. Every lane reads the **same** $B_{kj}$. It's $A$ that scatters the reads. Consecutive lanes are $K$ floats apart, a gap of 16 KiB at $K=4096$. The stores to $C$ scatter too.

## Stage 1. Change which outputs share a warp

Swap the row and column assignments. The grid dimensions have to swap with them.

```cpp
const int row = blockIdx.y * blockDim.y + threadIdx.y;
const int col = blockIdx.x * blockDim.x + threadIdx.x;
// Launch with grid(ceil(N / 32.0), ceil(M / 32.0)).
```

At a given $k$, all 32 lanes now read the same $A_{ik}$. Their reads of $B$ cover 32 consecutive floats, and so do their writes to $C$. The GPU can combine these accesses into a few memory transactions. CUDA calls this *coalescing*.

![At fixed k, the varying operand changes from a strided column of A to a contiguous row segment of B. The gaps in the top row are compressed.](Attachments/sgemm/coalescing.png)

On [GPUs with compute capability 6.0 or later](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory), we can count 32-byte sectors for each warp instruction. A row of 32 floats occupies 128 bytes. It touches four sectors if it starts on a sector boundary and five if we shift it by one float. For our aligned 4096 case, the two loads in the loop look like this.

| Warp access at fixed $k$ | Stage 0 | Stage 1 |
|---|---:|---:|
| $A$ load | 32 sectors | 1 sector |
| $B$ load | 1 sector | 4 sectors |
| Total across the two loads | 33 sectors | 5 sectors |

Swapping two indices cut the sector count from 33 to 5. What happens on the next iteration? In stage 0 the warp reads the next float in each of those same 32 sectors of $A$. If they're still in cache, the second read costs much less than the first.

You can see where the sector count stops changing with [`stride.cu`](Attachments/sgemm/stride.cu). Each thread reads `x[t * stride]` and writes `out[t]`. Try strides of 1, 2, 4 and 8 floats. An aligned warp touches 4, 8, 16 and 32 input sectors. Strides of 16 and 32 spread the reads farther apart, but the count stays at 32.

## Stage 2. Load a tile once per block

There's still plenty of repeated work. One warp reads 32 consecutive entries of $B$. The warp computing the next row of $C$ reads exactly the same 32 entries. So do the other 30 warps in the block.

Let's have the block load those values once and share them. For the full dot products we need 32 rows of $A$ and 32 columns of $B$. At $K=4096$ that's 1 MiB. If we work through $K$ in slices of 32, the two tiles we need at any one time fit in $2\times32^2\times4=8192$ bytes of shared memory.

Here's a smaller version with $M=N=2$, $K=4$ and a slice width of two. Watch the top-left entry of $C$.

![Each pair of matching tiles contributes a 2 × 2 partial product. Adding the two partial products gives the final output.](Attachments/sgemm/slices.svg)

The first slice contributes $2\times1+1\times3=5$. The thread keeps that 5 in `acc` while the block replaces both tiles. The next slice adds $3\times2+2\times1=8$. Only the final 13 goes to global memory.

```cpp
template<int T>
__global__ void sgemm_shared(int M, int N, int K, float alpha,
                             const float *A, const float *B,
                             float beta, float *C) {
  __shared__ float As[T][T], Bs[T][T];
  int x = threadIdx.x, y = threadIdx.y;
  int i = blockIdx.y * T + y, j = blockIdx.x * T + x;
  float acc = 0;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[y][x] = i < M && k0+x < K ? A[i*K + k0+x] : 0;
    Bs[y][x] = k0+y < K && j < N ? B[(k0+y)*N + j] : 0;
    __syncthreads();
    for (int k = 0; k < T; ++k)
      acc += As[y][k] * Bs[k][x];
    __syncthreads();
  }
  if (i < M && j < N)
    C[i*N + j] = alpha * acc + (beta == 0 ? 0 : beta * C[i*N + j]);
}
```

Why two barriers? Without the first, a warp could start reading before its neighbors finish loading the tile. Without the second, it could overwrite the tile while another warp is still using it.

At the right edge, a thread whose output column falls outside $C$ might still need to load a valid element of $A$ for a neighbor. That's why the bounds checks moved inside the loop. Each thread fills any missing input with zero and reaches both barriers.

### Does the tile meet the bandwidth budget?

Let a block own $B_M \times B_N$ outputs and advance by $B_K$ along the reduction dimension. For full tiles, each slice needs $B_K(B_M+B_N)$ floats. There are $K/B_K$ slices and $MN/(B_MB_N)$ blocks. The requested input bytes are therefore

$$
D_{AB} = 4MNK\left(\frac{1}{B_M}+\frac{1}{B_N}\right).
$$

$B_K$ drops out of the formula. Doubling $B_K$ doubles the size of each slice and halves the number of slices. We save barriers, but we load the same number of floats. To save loads, make the output tile wider so each $A$ value serves more columns, or taller so each $B$ value serves more rows.

| Output tile | Requested input at 4096 | FLOP per input byte |
|---|---:|---:|
| $1 \times 1$ | 549.76 GB | 0.25 |
| $32 \times 32$ | 17.18 GB | 8 |
| $64 \times 64$ | 8.59 GB | 16 |
| $128 \times 128$ | 4.29 GB | 32 |

For a square tile of side $T$, we get $T/4$ FLOPs per input byte. Even at $128\times128$ the block reaches only 32. Add the final 67.11 MB write of $C$ and the kernel requests 4.36 GB in total. To fit our 3.44 GB DRAM budget, the caches need to supply about 0.93 GB of those reads. Neighboring blocks share rows of $A$ or columns of $B$, so there's room for that reuse.

There's a more immediate problem. Even a $64\times64$ tile takes 4096 threads if each thread computes one output. That's four times the [limit per block](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). We'll have to give each thread more work.

## What to look for in a profile

Before making the tile bigger, I'd like to know how much reuse the caches already give us. Here's how to capture stage 2 in Nsight Compute and dump the machine instructions (SASS) for comparison.

```bash
cuobjdump --dump-sass bench > bench.sass
ncu --set full --kernel-name-base function --kernel-name sgemm_shared \
    --launch-skip 5 --launch-count 1 -o stage2 ./bench 2 4096
```

The [kernel filter](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) counts matching launches. Skipping five gets us past two correctness checks and three warm-ups. I time kernels in a separate run because the profiler can replay them and flush caches between passes.

I start with the memory counters in the [Nsight Compute report](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

**How much reaches DRAM?** The $32\times32$ tile requests 17.18 GB of input. Compare that with DRAM read bytes in Memory Workload Analysis. L1 and L2 traffic help explain the gap.

**Can the scheduler keep issuing instructions?** A block of 1024 threads takes 32 warp slots. On [Ampere 8.6](https://docs.nvidia.com/cuda/archive/13.1.2/ampere-tuning-guide/index.html) an SM has 48 slots. The remaining 16 can't fit another block. On 8.0 there are 64 slots, enough for two blocks if registers and shared memory allow. Check eligible warps per scheduler to see how often there's work ready to run.

**What does one FMA cost?** The stage 2 loop reads two values from shared memory for every FMA. Find those loads in the SASS. If the profiler reports frequent MIO throttle stalls, check which instructions are waiting for space in the queue.

## Stage 3. Reuse one operand down a column

Give a thread eight outputs in one column. At a fixed $k$, all eight products use the same $B_{kj}$. We can load it once and keep eight partial sums.

In the code, `BM`, `BN` and `BK` set the block tile dimensions and slice depth. `TM` and `TN` give the height and width of one thread's patch. Starting here, the benchmark requires full tiles, so $M,N,K$ must be multiples of $B_M,B_N,B_K$ respectively.

```cpp
const int tcol = threadIdx.x % BN;
const int trow = threadIdx.x / BN;
// Inside the loop over k in the current shared tile:
const float b = Bs[k * BN + tcol];
#pragma unroll
for (int i = 0; i < TM; ++i)
  acc[i] += As[(trow * TM + i) * BK + k] * b;
```

With $(B_M,B_N,B_K)=(64,64,8)$ and $T_M=8$, we need $64\times64/8=512$ threads. Each input tile contains 512 floats. During the copy, thread $t$ loads word $t$ of each tile. During the multiply, it uses `trow` and `tcol` to find its eight outputs.

To see what the extra outputs buy us, compile stage 3 with `-DBLOCK3=32` and try `-DTM3=1`, then 2, 4 and 8. The global input count and slice depth stay fixed. The thread count changes, so compare occupancy as well as throughput.

There's one detail worth checking in the copy of $A$. A warp spans four rows of eight floats each. Each row fits exactly in one aligned sector. Those four separate runs cost the same four sectors as one contiguous run of 32 floats.

Each thread now reads $T_M+1$ shared values for $T_M$ FMAs. With eight outputs that's $9/8$ values per FMA, down from two. Even a very tall column will still cost us one new $A$ value per row. To reuse $A$ as well, we need another column.

## Stage 4. Turn the dot products into outer products

Say a thread has already loaded four values of $A$ and one of $B$. It has enough to update four sums in one column. Three more values from $B$ let it update a whole $4\times4$ patch.

![At one fixed k, the blue column and green row supply the operands. Orange marks the four products that both layouts compute.](Attachments/sgemm/outer.svg)

Take the blue 3 in the third row. It pairs with $1,3,2,4$ to add $3,9,6,12$ to four different sums. At the next $k$ we do it again with a new column of $A$ and a new row of $B$.

This is an *outer product*. In the default kernel the thread loads eight values into `a` and eight into `b`, then uses all 64 pairs.

```cpp
#pragma unroll
for (int i = 0; i < TM; ++i)
  a[i] = As[(trow * TM + i) * BK + k];
#pragma unroll
for (int j = 0; j < TN; ++j)
  b[j] = Bs[k * BN + tcol * TN + j];
#pragma unroll
for (int i = 0; i < TM; ++i)
  #pragma unroll
  for (int j = 0; j < TN; ++j)
    acc[i * TN + j] += a[i] * b[j];
```

The number of shared-memory values per FMA is now

$$
\frac{T_M+T_N}{T_MT_N}=\frac{1}{T_M}+\frac{1}{T_N}.
$$

It's the same formula we got for a block tile. A square patch gives the most reuse for a fixed number of outputs. A $1\times16$ patch needs 17 values for 16 FMAs. A $4\times4$ patch needs eight.

With $8\times8$ patches, 256 threads cover a $128\times128$ block tile. The price is 64 live sums per thread, plus operands and addresses. I check the compiler's register count and spill loads and stores here. If the sums spill to local memory, we pay for extra loads inside the very loop we set out to shorten.

## Stage 5. Move four floats at a time

So far we've counted floats. Now let's count instructions. A warp can read 512 contiguous bytes using four loads of one float per lane, or one wide load of a `float4` per lane. With aligned, coalesced accesses, both touch 16 sectors in total. The wide load can save instructions even when it saves no bytes.

Stage 5 loads groups of four floats from both inputs and writes four adjacent outputs at a time. For $A$, the order we want to read in global memory differs from the order we want inside the loop.

```cpp
// m and k locate the first word of a four-float group within the tile.
const float4 x = *reinterpret_cast<const float4 *>(&Ablk[m*K + k0 + k]);
As[(k+0)*BM + m] = x.x;
As[(k+1)*BM + m] = x.y;
As[(k+2)*BM + m] = x.z;
As[(k+3)*BM + m] = x.w;
```

In global memory, `x` picks up four consecutive values of $k$ in one row. The four stores put them in a column of the shared tile. Now the inner loop can read consecutive rows of the original $A$ at a fixed $k$ with `As[k*BM + m + i]`.

![A 4 × 4 tile before and after the shared-memory transpose. Each number identifies the same word in both layouts.](Attachments/sgemm/transpose.svg)

Find 7 in the diagram. It arrives with $5,6,7,8$. After the transpose, its neighbors in the third row are $3,11,15$. The thread can read $3,7,11,15$ together for $k=2$.

A [`float4` access needs 16-byte alignment](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#device-memory-accesses). The buffers come from `cudaMalloc`, the row strides $K$ and $N$ are multiples of four floats, and every vector starts at a multiple of four within a row. A view starting at `A + 1` breaks that alignment. Handle the prefix with scalar loads before switching to vectors.

To see which instructions we saved, compare the load and store widths in SASS for stages 4 and 5. The compiler can already emit wide loads for a scalar loop. Try the transpose on its own with the same tile sizes to see what the extra shared stores cost.

## Stage 6. Search the tile sizes

Why bother searching over tile sizes? Consider two ways of doubling a dimension in our $128\times128$ kernel.

Double $B_K$ from 8 to 16 and the block needs 16 KiB of shared memory instead of 8 KiB. It synchronizes half as often. Double $T_N$ from 8 to 16 and the block shrinks from 256 threads to 128. Each thread now has to keep 128 sums live. Which trade is cheaper depends on the GPU.

The [search script](Attachments/sgemm/tune.py) tries four choices each for $B_M,B_N,B_K$ and three each for $T_M,T_N$. It keeps full tiles and whole warps, with at most 1024 threads and 48 KiB of static shared memory per block. I also cap the search at 128 sums per thread.

```bash
python3 tune.py 4096 --dry-run
python3 tune.py 4096
```

For a size of 4096 the dry run leaves 392 of the 576 combinations. The second command compiles and tests them, then ranks successful runs in `tune.csv`. Rebuild with the winning `-DTUNE_...` flags. In a given binary `./bench 5` and `./bench 6` launch the same kernel with the same tile sizes.

I'd rerun the top five alongside the original configuration, alternating their order to see how stable the ranking is. In [Boehm's sweep](https://siboehm.com/articles/22/CUDA-MMM), the A6000 favored a $128\times128$ block tile with an $8\times8$ patch. The A100 favored $64\times64$ and $4\times4$. Both used a depth of 16.

We still have a choice even after we settle on a tile size. Which patches should belong to the same warp?

## Stage 7. Give each warp a tile

![How CUTLASS divides an output tile among warps and threads.](Attachments/sgemm/cutlass-hierarchy.png)

[View the full-resolution CUTLASS diagram](Attachments/sgemm/cutlass-hierarchy.png).

*From NVIDIA's [Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html), reproduced under the [CUTLASS license](Attachments/sgemm/cutlass-license.txt).*

The green rectangles show how CUTLASS divides a block tile among warps, then among threads. Let's try giving each warp a square of its own.

In stage 5's default layout, 16 thread patches span the width of the block. The first 32 threads cover a long $16\times128$ strip. In stage 7 we split the same $128\times128$ block tile into four $64\times64$ squares, one per warp.

![A block contains four warp tiles. Each lane owns an 8 by 4 patch at the same position in each of four strips within its warp tile.](Attachments/sgemm/warp.png)

Each warp divides its square into four strips of $64\times16$. Inside a strip the lanes form an $8\times4$ grid. Each lane owns an $8\times4$ patch and takes the same position in all four strips. That gives each of the 128 threads $4\times8\times4=128$ outputs.

### Follow lane 9

Here's the mapping for the default configuration.

```cpp
int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
int row0 = (warp / 2) * 64 + (lane / 4) * 8;
int col0 = (warp % 2) * 64 + (lane % 4) * 4;
for (int strip = 0; strip < 4; ++strip) {
  int col = col0 + 16 * strip;
  // Own rows row0..row0+7 and columns col..col+3 within the block.
}
```

For lane 9 of warp 0, `row0` is 16 and `col0` is 4. The lane owns rows 16 through 23. Its four patches start at columns 4, 20, 36 and 52. They all use the same eight values of $A$. Pairing those with 16 values of $B$ gives **128 products for 24 shared-memory values** at each $k$.

An ordinary $8\times16$ patch has exactly the same reuse. That makes it a useful comparison. Rebuild stage 5 with $(B_M,B_N,B_K,T_M,T_N)=(128,128,16,8,16)$. Both versions have 128 threads per block, 128 sums per thread and the same 24 inputs per step. What changes is which columns the warp reads together.

### Which lanes share a memory bank?

Number the 32-bit words in shared memory starting at zero. In the [bank layout](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) we're using, word $w$ maps to bank $w\bmod 32$. Lanes reading the same word can share a broadcast. If they ask for different words in the same bank in one scalar request, the bank has to serve them in separate steps.

Take one scalar load of $B$ at a fixed $k$. In the default stage 5 layout the distinct offsets are $0,8,16,\ldots,120$ relative to the first word. Reduce them modulo 32 and you're left with four banks, each serving four words. In stage 7 the offsets within a strip are $0,4,8,12$. Each lands in a different bank.

On the $A$ side the pattern gets worse. The eight row groups start eight words apart, so groups zero and four share a bank. So do groups one and five, two and six, and three and seven.

| Mapping | $A$ words per occupied bank | $B$ words per occupied bank |
|---|---:|---:|
| Stage 5, $8 \times 8$ | 1 | 4 |
| Stage 5, matched $8 \times 16$ | 1 | 4 |
| Stage 7, four $8 \times 4$ patches | 2 | 1 |

Each row counts distinct words per bank for one scalar load after merging broadcasts. For a wide load, compare actual and ideal wavefronts in Nsight Compute. Even a conflict-free wide load can take several steps. Check the stores that fill the shared tiles separately.

## Why the same work can fill 1,024 blocks or just four

One last experiment. Run the same warp-tiled kernel twice. Each matrix product takes 8.59 GFLOP and fits the tiles exactly.

```bash
./bench 7 4096 4096 256
./bench 7 256 256 65536
```

| $M \times N \times K$ | Output blocks | Slices per block |
|---|---:|---:|
| $4096 \times 4096 \times 256$ | 1024 | 16 |
| $256 \times 256 \times 65536$ | 4 | 4096 |

![Each small square represents one 128 × 128 output tile. The same scale shows a 32 × 32 grid on the left and a 2 × 2 grid on the right.](Attachments/sgemm/grid.svg)

Both grids perform 16,384 slice updates. On the left, 1,024 blocks each work through 16 slices. On the right, four blocks each work through 4,096 slices.

That's the catch with assigning one block to each output tile. Making the dot products longer gives the existing blocks more work. It doesn't create any new blocks. The second product can keep at most **four SMs** busy at once.

For that second shape I'd split the long dot products across blocks. [CUTLASS calls this split-K](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html). Each block computes a partial product, and a reduction adds the partial sums. The reduction costs extra memory traffic. It also has to add $\beta C$ just once, or each split would count the old value again.

We started with two threads reading the same row of $A$. I spent most of this post trying to get more use out of each load. For this last matrix I'd happily pay for a few more reads and writes to get the rest of the GPU involved.

The [experiment guide](Attachments/sgemm/experiments.txt) and [source archive](Attachments/sgemm/sgemm.zip) include the commands and code for all eight stages. Boehm's original kernels are in [SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA).
