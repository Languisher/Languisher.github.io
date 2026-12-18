#pragma once
#include <cuda_runtime.h>

// One thread per element of C. threadIdx.x walks down a column of C.
__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = alpha * acc + (beta == 0 ? 0.0f : beta * C[row * N + col]);
  }
}

// Same arithmetic. threadIdx.x now walks along a row of C.
__global__ void sgemm_coalesced(int M, int N, int K, float alpha, const float *A,
                                const float *B, float beta, float *C) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = alpha * acc + (beta == 0 ? 0.0f : beta * C[row * N + col]);
  }
}

// A block of TILE x TILE threads computes a TILE x TILE tile of C.
// It walks along K in steps of TILE, copying one tile of A and one tile of B
// into shared memory at each step.
template <const int TILE>
__global__ void sgemm_shared(int M, int N, int K, float alpha, const float *A,
                             const float *B, float beta, float *C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  const int tx = threadIdx.x;  // column inside the tile
  const int ty = threadIdx.y;  // row inside the tile
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    // Each thread fetches one element of each tile. Out-of-range elements
    // become zeros, to handle partial tiles.
    As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + (k0 + tx)] : 0.0f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
    __syncthreads();  // both tiles are complete before anyone reads them

    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();  // everyone is done reading before the tiles are overwritten
  }
  if (row < M && col < N) C[row * N + col] = alpha * acc + (beta == 0 ? 0.0f : beta * C[row * N + col]);
}

// Each thread computes TM vertically stacked elements of C.
// The block tile is BM x BN, the K step is BK. Requires M % BM == 0,
// N % BN == 0, K % BK == 0. Launch with BM * BN / TM threads per block.
template <const int BM, const int BN, const int BK, const int TM>
__global__ void sgemm_tile1d(int M, int N, int K, float alpha, const float *A,
                             const float *B, float beta, float *C) {
  constexpr int NTHREADS = BM * BN / TM;
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int tcol = tid % BN;  // column of C inside the block tile
  const int trow = tid / BN;  // which group of TM rows this thread owns

  // Top-left corners of this block's slices of A, B and C.
  const float *Ablk = A + blockIdx.y * BM * K;
  const float *Bblk = B + blockIdx.x * BN;
  float *Cblk = C + blockIdx.y * BM * N + blockIdx.x * BN;

  float acc[TM] = {0.0f};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // Thread t copies elements t, t + NTHREADS, t + 2 * NTHREADS, ... of each tile.
    for (int i = tid; i < BM * BK; i += NTHREADS)
      As[i] = Ablk[(i / BK) * K + k0 + (i % BK)];
    for (int i = tid; i < BK * BN; i += NTHREADS)
      Bs[i] = Bblk[(k0 + i / BN) * N + (i % BN)];
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      const float b = Bs[k * BN + tcol];  // one load, reused TM times
      #pragma unroll
      for (int i = 0; i < TM; ++i) acc[i] += As[(trow * TM + i) * BK + k] * b;
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    float *c = &Cblk[(trow * TM + i) * N + tcol];
    *c = alpha * acc[i] + (beta == 0 ? 0.0f : beta * *c);
  }
}

// Each thread computes a TM x TN patch of C as a sum of outer products.
// Launch with (BM / TM) * (BN / TN) threads per block.
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemm_tile2d(int M, int N, int K, float alpha, const float *A,
                             const float *B, float beta, float *C) {
  constexpr int NTHREADS = (BM / TM) * (BN / TN);
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int tcol = tid % (BN / TN);  // patch column inside the block tile
  const int trow = tid / (BN / TN);  // patch row inside the block tile

  const float *Ablk = A + blockIdx.y * BM * K;
  const float *Bblk = B + blockIdx.x * BN;
  float *Cblk = C + blockIdx.y * BM * N + blockIdx.x * BN;

  float acc[TM * TN] = {0.0f};
  float a[TM], b[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * BK; i += NTHREADS)
      As[i] = Ablk[(i / BK) * K + k0 + (i % BK)];
    for (int i = tid; i < BK * BN; i += NTHREADS)
      Bs[i] = Bblk[(k0 + i / BN) * N + (i % BN)];
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      // TM + TN shared-memory loads ...
      #pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[(trow * TM + i) * BK + k];
      #pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + tcol * TN + j];
      // ... feed TM * TN multiply-adds that touch only registers.
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += a[i] * b[j];
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      float *c = &Cblk[(trow * TM + i) * N + tcol * TN + j];
      *c = alpha * acc[i * TN + j] + (beta == 0 ? 0.0f : beta * *c);
    }
}

// Stage 4 with 16-byte loads and stores. As is stored transposed (As[k][m]).
// Extra requirements: BK % 4 == 0, BN % 4 == 0, TN % 4 == 0, and A, B, C
// allocated with cudaMalloc (so that every row starts on a 16-byte boundary
// once N % 4 == 0 and K % 4 == 0).
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemm_vec(int M, int N, int K, float alpha, const float *A,
                          const float *B, float beta, float *C) {
  constexpr int NTHREADS = (BM / TM) * (BN / TN);
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0, "float4 access needs multiples of 4");
  __shared__ __align__(16) float As[BK * BM];  // transposed: As[k * BM + m]
  __shared__ __align__(16) float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int tcol = tid % (BN / TN);
  const int trow = tid / (BN / TN);

  const float *Ablk = A + blockIdx.y * BM * K;
  const float *Bblk = B + blockIdx.x * BN;
  float *Cblk = C + blockIdx.y * BM * N + blockIdx.x * BN;

  float acc[TM * TN] = {0.0f};
  float a[TM], b[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    // One float4 = four neighbouring floats eligible for a wide load.
    for (int v = tid; v < BM * BK / 4; v += NTHREADS) {
      const int m = v / (BK / 4);
      const int k = (v % (BK / 4)) * 4;
      const float4 x = reinterpret_cast<const float4 *>(&Ablk[m * K + k0 + k])[0];
      As[(k + 0) * BM + m] = x.x;  // scatter into the transposed tile
      As[(k + 1) * BM + m] = x.y;
      As[(k + 2) * BM + m] = x.z;
      As[(k + 3) * BM + m] = x.w;
    }
    for (int v = tid; v < BK * BN / 4; v += NTHREADS) {
      const int k = v / (BN / 4);
      const int n = (v % (BN / 4)) * 4;
      reinterpret_cast<float4 *>(&Bs[k * BN + n])[0] =
          reinterpret_cast<const float4 *>(&Bblk[(k0 + k) * N + n])[0];
    }
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      // Both register fills now read consecutive shared-memory words.
      #pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[k * BM + trow * TM + i];
      #pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + tcol * TN + j];
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += a[i] * b[j];
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4 *dst = reinterpret_cast<float4 *>(&Cblk[(trow * TM + i) * N + tcol * TN + j]);
      float4 c = beta == 0 ? float4{} : dst[0];
      c.x = alpha * acc[i * TN + j + 0] + beta * c.x;
      c.y = alpha * acc[i * TN + j + 1] + beta * c.y;
      c.z = alpha * acc[i * TN + j + 2] + beta * c.z;
      c.w = alpha * acc[i * TN + j + 3] + beta * c.w;
      dst[0] = c;
    }
}

// Three levels of tiling: block tile (BM x BN) -> warp tile (WM x WN) ->
// thread patch (TM x TN). Each thread repeats its patch RM x RN times across
// the warp tile. Same size requirements as stage 5.
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int RN, const int TM, const int TN, const int NTHREADS>
__global__ void __launch_bounds__(NTHREADS)
sgemm_warptile(int M, int N, int K, float alpha, const float *A, const float *B,
               float beta, float *C) {
  constexpr int WARP = 32;
  constexpr int RM = (WM * WN) / (WARP * TM * TN * RN);  // repeats along M
  static_assert(BM % WM == 0 && BN % WN == 0 && WM % RM == 0 && WN % RN == 0);
  static_assert((WM / RM) % TM == 0 && (WN / RN) % TN == 0);
  constexpr int SM = WM / RM;  // rows covered by the warp in one repeat
  constexpr int SN = WN / RN;  // columns covered by the warp in one repeat
  static_assert((SM / TM) * (SN / TN) == WARP, "a warp must cover one SM x SN sub-tile");
  static_assert((BM / WM) * (BN / WN) * WARP == NTHREADS, "warp tiles must cover the block tile");
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0, "float4 access needs multiples of 4");

  __shared__ __align__(16) float As[BK * BM];  // transposed: As[k * BM + m]
  __shared__ __align__(16) float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int warp = tid / WARP;           // which warp of the block
  const int lane = tid % WARP;           // which thread of the warp
  const int wrow = warp / (BN / WN);     // warp tile position inside the block tile
  const int wcol = warp % (BN / WN);
  const int lrow = lane / (SN / TN);     // thread position inside the sub-tile
  const int lcol = lane % (SN / TN);

  const float *Ablk = A + blockIdx.y * BM * K;
  const float *Bblk = B + blockIdx.x * BN;
  float *Cwarp = C + (blockIdx.y * BM + wrow * WM) * N + blockIdx.x * BN + wcol * WN;

  float acc[RM * TM * RN * TN] = {0.0f};
  float a[RM * TM], b[RN * TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int v = tid; v < BM * BK / 4; v += NTHREADS) {
      const int m = v / (BK / 4);
      const int k = (v % (BK / 4)) * 4;
      const float4 x = reinterpret_cast<const float4 *>(&Ablk[m * K + k0 + k])[0];
      As[(k + 0) * BM + m] = x.x;
      As[(k + 1) * BM + m] = x.y;
      As[(k + 2) * BM + m] = x.z;
      As[(k + 3) * BM + m] = x.w;
    }
    for (int v = tid; v < BK * BN / 4; v += NTHREADS) {
      const int k = v / (BN / 4);
      const int n = (v % (BN / 4)) * 4;
      reinterpret_cast<float4 *>(&Bs[k * BN + n])[0] =
          reinterpret_cast<const float4 *>(&Bblk[(k0 + k) * N + n])[0];
    }
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int rm = 0; rm < RM; ++rm)
        #pragma unroll
        for (int i = 0; i < TM; ++i)
          a[rm * TM + i] = As[k * BM + wrow * WM + rm * SM + lrow * TM + i];
      #pragma unroll
      for (int rn = 0; rn < RN; ++rn)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
          b[rn * TN + j] = Bs[k * BN + wcol * WN + rn * SN + lcol * TN + j];
      #pragma unroll
      for (int i = 0; i < RM * TM; ++i)
        #pragma unroll
        for (int j = 0; j < RN * TN; ++j) acc[i * RN * TN + j] += a[i] * b[j];
    }
    __syncthreads();
  }
  #pragma unroll
  for (int rm = 0; rm < RM; ++rm)
    #pragma unroll
    for (int rn = 0; rn < RN; ++rn) {
      float *Csub = Cwarp + rm * SM * N + rn * SN;
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
          float4 *dst = reinterpret_cast<float4 *>(&Csub[(lrow * TM + i) * N + lcol * TN + j]);
          const float *r = &acc[(rm * TM + i) * RN * TN + rn * TN + j];
          float4 c = beta == 0 ? float4{} : dst[0];
          c.x = alpha * r[0] + beta * c.x;
          c.y = alpha * r[1] + beta * c.y;
          c.z = alpha * r[2] + beta * c.z;
          c.w = alpha * r[3] + beta * c.w;
          dst[0] = c;
        }
    }
}
