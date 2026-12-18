// bench.cu -- correctness check and timing for every kernel in kernels.cuh
// build: nvcc -O3 -std=c++17 bench.cu -o bench -lcublas
// run:   ./bench <stage 0..7> [size | M N K]        e.g.  ./bench 2 4096
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "kernels.cuh"

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// Stop with a readable message if a CUDA call fails.
static void CHECK(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
    exit(1);
  }
}

static void check_blas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cuBLAS error %d\n", int(status));
    exit(1);
  }
}

#ifndef TILE2
#define TILE2 32
#endif
#ifndef BLOCK3
#define BLOCK3 64
#endif
#ifndef TM3
#define TM3 8
#endif
static_assert(TILE2 > 0 && TILE2 <= 32);
static_assert(BLOCK3 % TM3 == 0 && BLOCK3 * BLOCK3 / TM3 <= 1024);

// Tile sizes for stages 4 to 6. Override on the command line, for example
//   nvcc ... -DTUNE_BM=64 -DTUNE_BN=64 -DTUNE_BK=16 -DTUNE_TM=4 -DTUNE_TN=4
#ifndef TUNE_BM
#define TUNE_BM 128
#endif
#ifndef TUNE_BN
#define TUNE_BN 128
#endif
#ifndef TUNE_BK
#define TUNE_BK 8
#endif
#ifndef TUNE_TM
#define TUNE_TM 8
#endif
#ifndef TUNE_TN
#define TUNE_TN 8
#endif

static_assert(TUNE_BM % TUNE_TM == 0 && TUNE_BN % TUNE_TN == 0);
static_assert((TUNE_BM / TUNE_TM) * (TUNE_BN / TUNE_TN) <= 1024);

static void launch(int stage, int M, int N, int K, float alpha, const float *A,
                   const float *B, float beta, float *C) {
  switch (stage) {
    case 0: {  // threadIdx.x indexes rows, so the grid's x extent covers M
      dim3 block(32, 32), grid(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
      sgemm_naive<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
    case 1: {  // from here on, x indexes columns
      dim3 block(32, 32), grid(CEIL_DIV(N, 32), CEIL_DIV(M, 32));
      sgemm_coalesced<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
    case 2: {
      dim3 block(TILE2, TILE2), grid(CEIL_DIV(N, TILE2), CEIL_DIV(M, TILE2));
      sgemm_shared<TILE2><<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
    case 3: {
      dim3 block(BLOCK3 * BLOCK3 / TM3), grid(N / BLOCK3, M / BLOCK3);
      sgemm_tile1d<BLOCK3, BLOCK3, 8, TM3><<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
    case 4: {
      dim3 block((TUNE_BM / TUNE_TM) * (TUNE_BN / TUNE_TN)), grid(N / TUNE_BN, M / TUNE_BM);
      sgemm_tile2d<TUNE_BM, TUNE_BN, TUNE_BK, TUNE_TM, TUNE_TN><<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
#if TUNE_BK % 4 == 0 && TUNE_BN % 4 == 0 && TUNE_TN % 4 == 0  // the float4 kernel needs multiples of 4
    case 5:
    case 6: {  // stage 6 is stage 5 rebuilt with tuned -D values
      dim3 block((TUNE_BM / TUNE_TM) * (TUNE_BN / TUNE_TN)), grid(N / TUNE_BN, M / TUNE_BM);
      sgemm_vec<TUNE_BM, TUNE_BN, TUNE_BK, TUNE_TM, TUNE_TN><<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
#endif
    case 7: {
      dim3 block(128), grid(N / 128, M / 128);
      sgemm_warptile<128, 128, 16, 64, 64, 4, 8, 4, 128><<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    } break;
    default:
      fprintf(stderr, "unknown stage %d\n", stage);
      exit(1);
  }
  CHECK(cudaGetLastError());
}

// Row-major C = alpha*A*B + beta*C through column-major cuBLAS: compute
// C^T = B^T * A^T, which uses the same three buffers with swapped roles.
static void reference(cublasHandle_t h, int M, int N, int K, float alpha, const float *A,
                      const float *B, float beta, float *C) {
  check_blas(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
}

// Median event time of `run` in milliseconds, measured on the GPU's own clock.
template <typename F>
static double median_ms(F run, int warmup = 3, int reps = 15) {
  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0));
  CHECK(cudaEventCreate(&t1));
  for (int i = 0; i < warmup; ++i) run();
  CHECK(cudaDeviceSynchronize());
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    CHECK(cudaEventRecord(t0));
    run();
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    CHECK(cudaEventElapsedTime(&ms[i], t0, t1));
  }
  CHECK(cudaEventDestroy(t0));
  CHECK(cudaEventDestroy(t1));
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

static int number(const char *arg) {
  char *end;
  long n = strtol(arg, &end, 10);
  if (end == arg || *end || n < 0 || n > INT_MAX) exit(2);
  return int(n);
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3 && argc != 5) {
    fprintf(stderr, "Usage: ./bench stage [size | M N K]\n");
    return 2;
  }
  const int stage = number(argv[1]);
  const int M = argc > 2 ? number(argv[2]) : 4096;
  const int N = argc == 5 ? number(argv[3]) : M;
  const int K = argc == 5 ? number(argv[4]) : M;
  const size_t na = size_t(M) * K, nb = size_t(K) * N, nc = size_t(M) * N;
  if (stage > 7 || !M || !N || !K || std::max({na, nb, nc}) > INT_MAX ||
      std::max({M, N, K}) > INT_MAX - 1024) {
    fprintf(stderr, "Invalid stage, shape or 32-bit index range\n");
    return 2;
  }
  if (stage >= 3) {
    int bm = stage == 3 ? BLOCK3 : stage == 7 ? 128 : TUNE_BM;
    int bn = stage == 3 ? BLOCK3 : stage == 7 ? 128 : TUNE_BN;
    int bk = stage == 3 ? 8 : stage == 7 ? 16 : TUNE_BK;
    if (M % bm || N % bn || K % bk) {
      fprintf(stderr, "M, N, K must be multiples of %d, %d, %d\n", bm, bn, bk);
      return 2;
    }
  }

  std::vector<float> hA(na), hB(nb), hC(nc), out(nc), ref(nc);
  srand(42);
  for (auto *v : {&hA, &hB, &hC})
    for (auto &x : *v) x = rand() / float(RAND_MAX) * 2.0f - 1.0f;
  float *A, *B, *C, *Cref;
  const size_t bytes = nc * sizeof(float);
  CHECK(cudaMalloc(&A, na * sizeof(float)));
  CHECK(cudaMalloc(&B, nb * sizeof(float)));
  CHECK(cudaMalloc(&C, bytes));
  CHECK(cudaMalloc(&Cref, bytes));
  CHECK(cudaMemcpy(A, hA.data(), na * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(B, hB.data(), nb * sizeof(float), cudaMemcpyHostToDevice));

  cublasHandle_t h;
  check_blas(cublasCreate(&h));
  check_blas(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
  printf("stage %d, M=%d N=%d K=%d, cuBLAS pedantic FP32\n", stage, M, N, K);
  for (float beta : {3.0f, 0.0f}) {
    const float alpha = beta == 0 ? 1.0f : 0.5f;
    CHECK(cudaMemcpy(C, hC.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(Cref, hC.data(), bytes, cudaMemcpyHostToDevice));
    launch(stage, M, N, K, alpha, A, B, beta, C);
    reference(h, M, N, K, alpha, A, B, beta, Cref);
    CHECK(cudaMemcpy(out.data(), C, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ref.data(), Cref, bytes, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (size_t i = 0; i < nc; ++i) {
      double err = std::fabs(double(out[i]) - ref[i]);
      if (!std::isfinite(err) || err > 0.01 + 1e-4 * std::fabs(ref[i])) {
        fprintf(stderr, "Mismatch at (%zu,%zu): %.9g vs %.9g\n", i / N, i % N, out[i], ref[i]);
        return 1;
      }
      worst = std::max(worst, err);
    }
    printf("alpha=%g beta=%g max absolute error %.6g (ok)\n", alpha, beta, worst);
  }

  const double ms = median_ms([&] { launch(stage, M, N, K, 1, A, B, 0, C); });
  const double ms_ref = median_ms([&] { reference(h, M, N, K, 1, A, B, 0, Cref); });
  if (!(ms > 0 && ms_ref > 0)) return 1;
  const double flop = 2.0 * M * N * K;
  printf("mine:   %9.6f ms %9.1f GFLOP/s\n", ms, flop / (ms * 1e6));
  printf("cuBLAS: %9.6f ms %9.1f GFLOP/s\n", ms_ref, flop / (ms_ref * 1e6));
  printf("ratio: %.1f%% of cuBLAS\n", 100.0 * ms_ref / ms);
  check_blas(cublasDestroy(h));
  CHECK(cudaFree(A));
  CHECK(cudaFree(B));
  CHECK(cudaFree(C));
  CHECK(cudaFree(Cref));
}
