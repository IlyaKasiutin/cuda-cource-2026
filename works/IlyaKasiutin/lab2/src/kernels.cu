#include <cuda_runtime.h>

#include <cstddef>

#include "kernels.h"

namespace {

__device__ std::size_t RowIndex(int row, int col, int width) {
  return static_cast<std::size_t>(row) * width + col;
}

__global__ void GemmNaive(const float* a, const float* b, float* c, int m,
                          int k, int n) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= m || col >= n) {
    return;
  }

  float sum = 0.f;
  for (int p = 0; p < k; ++p) {
    sum += a[RowIndex(row, p, k)] * b[RowIndex(p, col, n)];
  }
  c[RowIndex(row, col, n)] = sum;
}

template <int T>
__global__ void GemmTiled(const float* a, const float* b, float* c, int m,
                          int k, int n) {
  __shared__ float tile_a[T][T];
  __shared__ float tile_b[T][T];
  const int x = threadIdx.x;
  const int y = threadIdx.y;
  const int col = blockIdx.x * T + x;
  const int row = blockIdx.y * T + y;
  float sum = 0.f;

  for (int start = 0; start < k; start += T) {
    tile_a[y][x] =
        (row < m && start + x < k) ? a[RowIndex(row, start + x, k)] : 0.f;
    tile_b[y][x] =
        (start + y < k && col < n) ? b[RowIndex(start + y, col, n)] : 0.f;
    __syncthreads();

    for (int p = 0; p < T; ++p) {
      sum += tile_a[y][p] * tile_b[p][x];
    }
    __syncthreads();
  }
  if (row < m && col < n) {
    c[RowIndex(row, col, n)] = sum;
  }
}

template <int Stride>
__global__ void ReadBank(const float* input, float* output, int iters) {
  __shared__ volatile float tile[32][Stride];
  const int lane = threadIdx.x;
  const int base = blockIdx.x * 32 * 32;
  for (int row = 0; row < 32; ++row) {
    tile[row][lane] = input[base + row * 32 + lane];
  }
  __syncthreads();

  float value = 0.f;
  for (int iter = 0; iter < iters; ++iter) {
    value += tile[lane][0];
  }
  output[blockIdx.x * 32 + lane] = value;
}

}  // namespace

void LaunchNaive(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile) {
  const dim3 block(tile, tile);
  const dim3 grid((n + tile - 1) / tile, (m + tile - 1) / tile);
  GemmNaive<<<grid, block>>>(a, b, c, m, k, n);
}

void LaunchTiled(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile) {
  const dim3 block(tile, tile);
  const dim3 grid((n + tile - 1) / tile, (m + tile - 1) / tile);
  if (tile == 8) {
    GemmTiled<8><<<grid, block>>>(a, b, c, m, k, n);
  } else if (tile == 16) {
    GemmTiled<16><<<grid, block>>>(a, b, c, m, k, n);
  } else {
    GemmTiled<32><<<grid, block>>>(a, b, c, m, k, n);
  }
}

void LaunchBankRead(const float* input, float* output, int tiles, int iters,
                    bool padded) {
  if (padded) {
    ReadBank<33><<<tiles, 32>>>(input, output, iters);
  } else {
    ReadBank<32><<<tiles, 32>>>(input, output, iters);
  }
}
