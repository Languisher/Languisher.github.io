---
url: /blog/cuda/cuda-indexing/
title: CUDA Grids, Blocks, and Thread Indexing
content_lang: en
date: '2026-03-04T14:45:48.564Z'
author: Nan Lin
draft: false
tags:
- CUDA
categories:
- cuda
- ai-infra
show_toc: true
aliases:
- /posts/cuda-indexing/
- /en/posts/cuda-indexing/
lastmod: '2026-04-26T10:18:01.000Z'
abbrlink: cuda-indexing
description: A kernel launch creates a grid of thread blocks.
---

A kernel launch creates a grid of thread blocks. Each block contains threads with the same block dimensions. The programmer chooses how these coordinates map to data. Two kernels with the same number of threads can access memory very differently.

![A two-dimensional grid of two-dimensional blocks.](/media/posts/cuda/Attachments/CUDAIndexing.png)

## Launch geometry

```cpp
__global__ void myKernel(float* a, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols)
        a[static_cast<size_t>(row) * cols + col] *= 2.0f;
}
// For positive dimensions, launch from a host function.
void scale(float* a, int rows, int cols) {
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    myKernel<<<grid, block>>>(a, rows, cols);
}
```

Inside the kernel, `gridDim` counts blocks and `blockDim` counts threads per block. `blockIdx` selects the block and `threadIdx` selects the thread within it. A block runs on one streaming multiprocessor. Several blocks can be resident together if resources permit. Check the device and kernel limits before choosing a shape. A limit of 1024 threads per block applies to the product of the dimensions on many devices.

![Both blocks and threads can have three coordinates.](/media/posts/cuda/Attachments/CUDAIndexing3D.png)

## Two ways to flatten indices

Within a block with shape $(b_x,b_y,b_z)$, the thread index is $t=x+b_x(y+b_yz)$. Flatten block indices in the same order to get $b$. A unique block-major index is $b(b_x b_y b_z)+t$.

![Flattening all threads in one block before moving to the next.](/media/posts/cuda/Attachments/FlattenedIndexingIllustration.png)

For a row-major image, compute global row and column separately, then use `row * width + col`. The image width excludes padded launch lanes. That ordering generally differs from the block-major index.

## Four launch shapes

![A one-dimensional grid and block give the usual vector index.](/media/posts/cuda/Attachments/1DGrid1DBlock.png)

With a 1D grid of 2D blocks, flatten the thread coordinates within a block before adding the block offset.

![A block holds several rows of threads.](/media/posts/cuda/Attachments/1DGrid2DBlock.png)

For a 2D grid of 1D blocks, the block index is `blockIdx.y * gridDim.x + blockIdx.x`. Multiply it by `blockDim.x` and add `threadIdx.x` for a linear buffer.

![A row of blocks need not correspond to a row of data.](/media/posts/cuda/Attachments/2DGrid1DBlock.png)

![With two-dimensional blocks and grids, map x to columns and y to rows for a row-major image.](/media/posts/cuda/Attachments/2DGrid2DBlock.png)

See NVIDIA's [CUDA C++ introduction](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html) for the execution hierarchy.

## Related reading

- [CUDA Thread Indexing](https://anuradha-15.medium.com/cuda-thread-indexing-fb9910cba084)
- [Mastering CUDA Kernel Development: A Comprehensive Guide](https://medium.com/@omkarpast/mastering-cuda-kernel-development-a-comprehensive-guide-1f3032666b94)
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM)
