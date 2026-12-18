---
url: /blog/cuda/cuda-basics/
title: A CUDA Vector Addition Kernel
content_lang: en
date: '2026-04-27T13:50:54.653Z'
author: Nan Lin
draft: false
tags:
- CUDA
categories:
- cuda
- ai-infra
show_toc: true
aliases:
- /posts/cuda-basics/
- /en/posts/cuda-basics/
abbrlink: cuda-basics
description: Vector addition gives each output element a single writer.
---

Vector addition gives each output element a single writer. This example allocates host and device buffers, copies two inputs to the GPU, launches a kernel, and checks every result against a CPU implementation.

![The host launches a grid and each active thread adds one pair of elements.](/media/posts/cuda/Attachments/CUDAToyexample.png)

## Launch and bounds

For 1,025 elements and 256 threads per block, ceiling division launches five blocks. Only one thread in the final block has a valid element. The guard prevents the remaining threads from reading or writing past the allocation.

The host uses pinned memory for the transfer buffers. The kernel launch itself is asynchronous. `cudaGetLastError` checks the launch and `cudaDeviceSynchronize` waits for execution errors before verification. Pinned host allocations and device allocations require different deallocation functions.

## Complete example

Save the example as `vector_add.cu` and compile with `nvcc -O2 vector_add.cu -o vector_add` on a CUDA development machine.

```cpp
#include <iostream>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#define CUDA_CHECK(expr_to_check) do {                         \
    cudaError_t result = expr_to_check;                        \
    if (result != cudaSuccess) {                               \
        fprintf(stderr,                                        \
                "CUDA Runtime Error: %s:%i:%d = %s\n",         \
                __FILE__,                                      \
                __LINE__,                                      \
                result,                                        \
                cudaGetErrorString(result)); std::exit(EXIT_FAILURE);                   \
    }                                                          \
} while (0)

// Helper function: randomly initialize array
void initArray(float* A, int length)
{
    

    for (int i = 0; i < length; i++) {
        A[i] = rand() / static_cast<float>(RAND_MAX);
    }
}

__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;

    if (x < vectorLength) {
        C[x] = A[x] + B[x];
    }
}

// CPU version
void seqAdd(float* A, float* B, float* C, int vectorLength)
{
    for (int x = 0; x < vectorLength; x++) {
        C[x] = A[x] + B[x];
    }
}

// Helper function: check correctness
bool vectorApproximatelyEqual(float* A, float* B, int length, float epsilon = 0.00001f)
{
    for (int i = 0; i < length; i++) {
        if (!(std::fabs(A[i] - B[i]) <= epsilon)) {
            printf("Index %d mismatch: %f != %f\n", i, A[i], B[i]);
            return false;
        }
    }

    return true;
}

int main()
{
    std::srand(1);
    int vectorLength = 1025;

    // [Part 1] Preparation
    // 1. Allocate host memory
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;

    CUDA_CHECK(cudaMallocHost(&A, vectorLength * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&B, vectorLength * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&C, vectorLength * sizeof(float)));

    // 2. Allocate device memory
    float* devA = nullptr;
    float* devB = nullptr;
    float* devC = nullptr;

    CUDA_CHECK(cudaMalloc(&devA, vectorLength * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&devB, vectorLength * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&devC, vectorLength * sizeof(float)));

    // 3. Random initialize on host
    initArray(A, vectorLength);
    initArray(B, vectorLength);

    // 4. Copy data to GPU
    CUDA_CHECK(cudaMemcpy(devA, A, vectorLength * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(devB, B, vectorLength * sizeof(float), cudaMemcpyHostToDevice));

    // 5. Initialize GPU output buffer
    CUDA_CHECK(cudaMemset(devC, 0, vectorLength * sizeof(float)));

    // [Part 2] Launch kernel
    int numThreads = 256;
    int numBlocks = (vectorLength + numThreads - 1) / numThreads;

    vecAdd<<<numBlocks, numThreads>>>(devA, devB, devC, vectorLength);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(C, devC, vectorLength * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify correctness
    float* compRes = static_cast<float*>(malloc(vectorLength * sizeof(float)));

    if (!compRes) return EXIT_FAILURE;
    seqAdd(A, B, compRes, vectorLength);

    bool ok = vectorApproximatelyEqual(C, compRes, vectorLength);
    if (ok) {
        std::cout << "CPU and GPU answers match" << std::endl;
    }

    // [Part 3] Free up
    free(compRes);

    CUDA_CHECK(cudaFree(devA));
    CUDA_CHECK(cudaFree(devB));
    CUDA_CHECK(cudaFree(devC));

    CUDA_CHECK(cudaFreeHost(A));
    CUDA_CHECK(cudaFreeHost(B));
    CUDA_CHECK(cudaFreeHost(C));

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

The comparison uses an absolute tolerance for these small inputs. This is a correctness example. A throughput benchmark would warm up the GPU, repeat launches, and distinguish transfer time from kernel time.

## Related reading

- [2.1. Intro to CUDA C++](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#intro-to-cuda-c)
