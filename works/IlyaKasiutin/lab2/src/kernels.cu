#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "kernels.h"

namespace {

constexpr int bank_iters = 1024;
constexpr int bank_tiles = 1024;

void CheckCuda(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::cerr << "ошибка CUDA: " << cudaGetErrorString(status) << '\n';
  std::exit(1);
}

__device__ std::size_t RowIndex(int row, int col, int width) {
  return static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(col);
}

__global__ void GemmNaive(const float* a, const float* b, float* c, int m,
                          int n, int k) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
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
                          int n, int k) {
  __shared__ float tile_a[T][T];
  __shared__ float tile_b[T][T];
  const int x = threadIdx.x;
  const int y = threadIdx.y;
  const int row = blockIdx.x * T + x;
  const int col = blockIdx.y * T + y;
  float sum = 0.f;

  for (int start = 0; start < k; start += T) {
    tile_a[y][x] =
        (row < m && start + y < k) ? a[RowIndex(row, start + y, k)] : 0.f;
    tile_b[y][x] =
        (start + x < k && col < n) ? b[RowIndex(start + x, col, n)] : 0.f;
    __syncthreads();

#pragma unroll
    for (int p = 0; p < T; ++p) {
      sum += tile_a[p][x] * tile_b[y][p];
    }
    __syncthreads();
  }
  if (row < m && col < n) {
    c[RowIndex(row, col, n)] = sum;
  }
}

__device__ float ReadRepeated(volatile float* cell) {
  float value = 0.f;
  for (int iter = 0; iter < bank_iters; ++iter) {
    value += *cell;
  }
  return value;
}

__global__ void ReadBank32(const float* input, float* output) {
  __shared__ volatile float tile[32][32];
  const int lane = threadIdx.x;
  const int base = blockIdx.x * 32 * 32;
  for (int row = 0; row < 32; ++row) {
    tile[row][lane] = input[base + row * 32 + lane];
  }
  __syncthreads();
  output[blockIdx.x * 32 + lane] = ReadRepeated(&tile[lane][0]);
}

__global__ void ReadBank33(const float* input, float* output) {
  __shared__ volatile float tile[32][33];
  const int lane = threadIdx.x;
  const int base = blockIdx.x * 32 * 32;
  for (int row = 0; row < 32; ++row) {
    tile[row][lane] = input[base + row * 32 + lane];
  }
  __syncthreads();
  output[blockIdx.x * 32 + lane] = ReadRepeated(&tile[lane][0]);
}

float MedianOf(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  const std::size_t count = values.size();
  if (count % 2 == 1) {
    return values[count / 2];
  }
  return 0.5f * (values[count / 2 - 1] + values[count / 2]);
}

float TimeKernel(cudaEvent_t start, cudaEvent_t stop) {
  CheckCuda(cudaEventRecord(stop));
  CheckCuda(cudaEventSynchronize(stop));
  CheckCuda(cudaGetLastError());
  float elapsed = 0.f;
  CheckCuda(cudaEventElapsedTime(&elapsed, start, stop));
  return elapsed;
}

bool ColumnOk(const std::vector<float>& input,
              const std::vector<float>& output) {
  for (std::size_t i = 0; i < output.size(); ++i) {
    const float expected = input[i * 32] * static_cast<float>(bank_iters);
    if (output[i] != expected) {
      return false;
    }
  }
  return true;
}

bool CheckBank(const float* d_input, float* d_output,
               const std::vector<float>& input, bool padded) {
  if (padded) {
    ReadBank33<<<bank_tiles, 32>>>(d_input, d_output);
  } else {
    ReadBank32<<<bank_tiles, 32>>>(d_input, d_output);
  }
  CheckCuda(cudaDeviceSynchronize());
  CheckCuda(cudaGetLastError());
  std::vector<float> output(static_cast<std::size_t>(bank_tiles) * 32);
  CheckCuda(cudaMemcpy(output.data(), d_output, output.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  return ColumnOk(input, output);
}

std::vector<float> FillBankInput() {
  std::vector<float> input(static_cast<std::size_t>(bank_tiles) * 32 * 32);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 32));
  }
  return input;
}

void PrepareBank(const std::vector<float>& input, float** d_input,
                 float** d_output) {
  CheckCuda(cudaMalloc(d_input, input.size() * sizeof(float)));
  CheckCuda(cudaMalloc(
      d_output, static_cast<std::size_t>(bank_tiles) * 32 * sizeof(float)));
  CheckCuda(cudaMemcpy(*d_input, input.data(), input.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
  for (int i = 0; i < 3; ++i) {
    ReadBank32<<<bank_tiles, 32>>>(*d_input, *d_output);
    ReadBank33<<<bank_tiles, 32>>>(*d_input, *d_output);
  }
  CheckCuda(cudaDeviceSynchronize());
  CheckCuda(cudaGetLastError());
}

float MeasureKernel(cudaEvent_t start, cudaEvent_t stop, float* d_input,
                    float* d_output, bool padded) {
  CheckCuda(cudaEventRecord(start));
  if (padded) {
    ReadBank33<<<bank_tiles, 32>>>(d_input, d_output);
  } else {
    ReadBank32<<<bank_tiles, 32>>>(d_input, d_output);
  }
  return TimeKernel(start, stop);
}

void MeasureBank(float* d_input, float* d_output, int repeats,
                 std::vector<float>& conflict, std::vector<float>& padded) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CheckCuda(cudaEventCreate(&start));
  CheckCuda(cudaEventCreate(&stop));
  conflict.resize(static_cast<std::size_t>(repeats));
  padded.resize(static_cast<std::size_t>(repeats));
  for (int i = 0; i < repeats; ++i) {
    const std::size_t index = static_cast<std::size_t>(i);
    conflict[index] = MeasureKernel(start, stop, d_input, d_output, false);
    padded[index] = MeasureKernel(start, stop, d_input, d_output, true);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

}  // namespace

void LaunchNaive(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile) {
  const dim3 block(tile, tile);
  const dim3 grid((m + tile - 1) / tile, (n + tile - 1) / tile);
  GemmNaive<<<grid, block>>>(a, b, c, m, n, k);
  CheckCuda(cudaGetLastError());
}

void LaunchTiled(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile) {
  const dim3 block(tile, tile);
  const dim3 grid((m + tile - 1) / tile, (n + tile - 1) / tile);
  if (tile == 8) {
    GemmTiled<8><<<grid, block>>>(a, b, c, m, n, k);
  } else if (tile == 16) {
    GemmTiled<16><<<grid, block>>>(a, b, c, m, n, k);
  } else {
    GemmTiled<32><<<grid, block>>>(a, b, c, m, n, k);
  }
  CheckCuda(cudaGetLastError());
}

BankTimes LaunchBankBench(int repeats) {
  const std::vector<float> input = FillBankInput();
  float* d_input = nullptr;
  float* d_output = nullptr;
  PrepareBank(input, &d_input, &d_output);

  std::vector<float> conflict;
  std::vector<float> padded;
  MeasureBank(d_input, d_output, repeats, conflict, padded);

  BankTimes times;
  times.conflict_ms = MedianOf(conflict);
  times.padded_ms = MedianOf(padded);
  times.ok = CheckBank(d_input, d_output, input, false) &&
             CheckBank(d_input, d_output, input, true);
  cudaFree(d_output);
  cudaFree(d_input);
  return times;
}
