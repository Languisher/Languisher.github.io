// stride.cu -- build: nvcc -O3 stride.cu -o stride
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(status));
    exit(1);
  }
}

// Thread t reads one float, at index t * stride. Neighbouring threads of a
// warp therefore read addresses that are 4 * stride bytes apart.
__global__ void strided_gather(const float *x, int stride, float *out) {
  const size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  out[t] = x[t * stride];
}

int main() {
  const size_t n = (size_t)1 << 28;   // 2^28 floats = 1 GiB source array
  const size_t threads = n / 32;      // the same number of loads for every stride
  float *x, *out;
  if (cudaMalloc(&x, n * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMalloc(&out, threads * sizeof(float)) != cudaSuccess) return 1;
  check(cudaMemset(x, 0, n * sizeof(float)));

  cudaEvent_t t0, t1;
  check(cudaEventCreate(&t0));
  check(cudaEventCreate(&t1));
  for (int stride : {1, 2, 4, 8, 16, 32}) {
    std::vector<float> ms(15);
    for (int rep = -3; rep < 15; ++rep) {  // three untimed warm-up runs
      check(cudaEventRecord(t0));
      strided_gather<<<threads / 256, 256>>>(x, stride, out);
      check(cudaGetLastError());
      check(cudaEventRecord(t1));
      check(cudaEventSynchronize(t1));
      if (rep >= 0) check(cudaEventElapsedTime(&ms[rep], t0, t1));
    }
    std::sort(ms.begin(), ms.end());
    printf("stride %2d: %7.3f ms, %6.1f GB/s of useful reads\n", stride, ms[7],
           threads * sizeof(float) / (ms[7] * 1e6));
  }
  check(cudaEventDestroy(t0));
  check(cudaEventDestroy(t1));
  check(cudaFree(x));
  check(cudaFree(out));
  return 0;
}
