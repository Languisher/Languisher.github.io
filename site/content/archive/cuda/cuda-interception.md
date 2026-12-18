---
url: /blog/cuda/cuda-interception/
title: Tracing CUDA Runtime Calls with LD_PRELOAD
content_lang: en
date: '2026-05-27T16:15:59.465Z'
author: Nan Lin
draft: false
tags:
- CUDA
categories:
- cuda
- ai-infra
show_toc: true
aliases:
- /posts/cuda-interception/
- /en/posts/cuda-interception/
abbrlink: cuda-interception
description: A Linux application that dynamically resolves CUDA runtime symbols can be instrumented with a small shared library.
---

A Linux application that dynamically resolves CUDA runtime symbols can be instrumented with a small shared library. The wrapper below logs the launch dimensions of a kernel and the byte count of asynchronous memory copies, then forwards each call to the original implementation.

## Resolve the next symbol

The [dynamic linker](https://man7.org/linux/man-pages/man8/ld.so.8.html) can load a library before the ordinary dependencies of a process. Export the same C symbol and signature as the runtime function. With `RTLD_NEXT`, `dlsym` looks beyond the wrapper, avoiding a recursive call to the wrapper itself.

```cpp
// cuda_intercept.cpp
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdio.h>

using cudaLaunchKernel_t = cudaError_t (*)(
    const void*, dim3, dim3, void**, size_t, cudaStream_t);

using cudaMemcpyAsync_t = cudaError_t (*)(
    void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);

extern "C" cudaError_t cudaLaunchKernel(
    const void* func,
    dim3 gridDim,
    dim3 blockDim,
    void** args,
    size_t sharedMem,
    cudaStream_t stream) {

    static auto real_cudaLaunchKernel =
        (cudaLaunchKernel_t)dlsym(RTLD_NEXT, "cudaLaunchKernel");

    fprintf(stderr,
            "[CUDA LAUNCH] func=%p grid=(%u,%u,%u) block=(%u,%u,%u) shared=%zu stream=%p\n",
            const_cast<void*>(func),
            gridDim.x, gridDim.y, gridDim.z,
            blockDim.x, blockDim.y, blockDim.z,
            sharedMem,
            static_cast<void*>(stream));

    if (!real_cudaLaunchKernel) return cudaErrorSharedObjectSymbolNotFound;
    return real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);

}

extern "C" cudaError_t cudaMemcpyAsync(
    void* dst,
    const void* src,
    size_t count,
    cudaMemcpyKind kind,
    cudaStream_t stream) {

    static auto real_cudaMemcpyAsync =
        (cudaMemcpyAsync_t)dlsym(RTLD_NEXT, "cudaMemcpyAsync");

    fprintf(stderr,
            "[CUDA MEMCPY ASYNC] bytes=%zu kind=%d stream=%p\n",
            count,
            (int)kind,
            static_cast<void*>(stream));

    if (!real_cudaMemcpyAsync) return cudaErrorSharedObjectSymbolNotFound;
    return real_cudaMemcpyAsync(dst, src, count, kind, stream);

}
```

The wrapper returns an error if symbol lookup fails and preserves the real return code on success. Reporting a successful launch without executing the operation would leave the expected output unwritten.

## Trace a matrix multiplication

Save the following as `test.py`.

```python
# test.py
import torch

x = torch.randn(4096, 4096, device="cuda")
y = torch.randn(4096, 4096, device="cuda")

z = x @ y

torch.cuda.synchronize()

print(z.shape)
```

Build the wrapper with the CUDA headers, adjusting the include path for the local toolkit.

```bash
g++ -shared -fPIC cuda_intercept.cpp -o libcuda_intercept.so \
    -ldl -I/usr/local/cuda/include
```

Run the test with the wrapper enabled only for this process.

```bash
LD_PRELOAD=$PWD/libcuda_intercept.so python test.py
```

A trace line records a host API call. It does not measure GPU execution time. Synchronization waits for queued work, while logging can change host timing. Libraries using driver APIs, statically linked runtimes, or graph replay can execute kernels without invoking this particular wrapper for each one.

## Related reading

- [Singularity: Planet-Scale, Preemptive and Elastic Scheduling of AI Workloads](https://arxiv.org/abs/2202.07848)
