#include "cuda_check.h"
#include "kernels.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxCols = 16;

int BlockCount(int n) {
  int blocks = (n + kThreads - 1) / kThreads;
  if (blocks < 1) {
    return 1;
  }
  return blocks;
}

__device__ void SumBlock(float* s) {
  const int tid = threadIdx.x;
  __syncthreads();
  for (int stride = 1; stride < kThreads; stride *= 2) {
    const int left = 2 * stride * tid;
    if (left < kThreads) {
      s[left] += s[left + stride];
    }
    __syncthreads();
  }
}

__global__ void ScaleKernel(const float* in, float* out, int n, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = in[i] * scale;
  }
}

__global__ void AddBiasKernel(float* data, const float* bias, int cols,
                              int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    data[i] += bias[i % cols];
  }
}

__global__ void LossGradKernel(const float* pred, const float* target,
                               float* grad, float* squared, int n,
                               float inv_n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float diff = pred[i] - target[i];
    grad[i] = 2.f * diff * inv_n;
    squared[i] = diff * diff;
  }
}

__global__ void ReduceSumKernel(const float* in, float* out, int n,
                                float scale) {
  __shared__ float buf[kThreads];
  const int tid = threadIdx.x;
  float sum = 0.f;
  for (int i = blockIdx.x * kThreads + tid; i < n; i += kThreads * gridDim.x) {
    sum += in[i];
  }
  buf[tid] = sum;
  SumBlock(buf);
  if (tid == 0) {
    out[blockIdx.x] = buf[0] * scale;
  }
}

__global__ void SumColumnsKernel(const float* data, float* out, int rows,
                                 int cols) {
  __shared__ float tile[kThreads];
  __shared__ float buf[kThreads];
  const int col = blockIdx.x;
  const int tid = threadIdx.x;
  const int total = rows * cols;
  float sum = 0.f;
  for (int base = 0; base < total; base += kThreads) {
    const int i = base + tid;
    tile[tid] = i < total ? data[i] : 0.f;
    __syncthreads();
    if (i < total && (i % cols) == col) {
      sum += tile[tid];
    }
    __syncthreads();
  }
  buf[tid] = sum;
  SumBlock(buf);
  if (tid == 0) {
    out[col] = buf[0];
  }
}

__global__ void GatherKernel(const float* data_x, const float* data_y,
                             const int* index, float* x, float* y, int start,
                             int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int id = index[start + i];
    x[i] = data_x[id];
    y[i] = data_y[id];
  }
}

__global__ void GatherScaleKernelOptimized(const float* data_x,
                                           const float* data_y,
                                           const int* index, float* x, float* y,
                                           int start, int n, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int id = index[start + i];
    x[i] = data_x[id] * scale;
    y[i] = data_y[id];
  }
}

__global__ void LossReduceKernelOptimized(const float* pred,
                                          const float* target, float* grad,
                                          float* squared, float* loss,
                                          float* epoch_sum, int n,
                                          float inv_n) {
  __shared__ float buf[kThreads];
  const int tid = threadIdx.x;
  float sq = 0.f;
  if (tid < n) {
    const float diff = pred[tid] - target[tid];
    grad[tid] = 2.f * diff * inv_n;
    sq = diff * diff;
    squared[tid] = sq;
  }
  buf[tid] = sq;
  SumBlock(buf);
  if (tid == 0) {
    const float sum = buf[0];
    *loss = sum;
    if (epoch_sum != nullptr) {
      *epoch_sum += sum;
    }
  }
}

__global__ void SgdKernel(float* param, const float* grad, int n, float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    param[i] -= lr * grad[i];
  }
}

__global__ void AddScalarKernel(float* acc, const float* value) {
  if (threadIdx.x == 0) {
    *acc += *value;
  }
}

}  // namespace

void LaunchScale(const float* in, float* out, int n, float scale) {
  ScaleKernel<<<BlockCount(n), kThreads>>>(in, out, n, scale);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchAddBias(float* data, const float* bias, int rows, int cols) {
  const int total = rows * cols;
  AddBiasKernel<<<BlockCount(total), kThreads>>>(data, bias, cols, total);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchLossGrad(const float* pred, const float* target, float* grad,
                    float* squared, int n) {
  const float inv_n = 1.f / static_cast<float>(n);
  LossGradKernel<<<BlockCount(n), kThreads>>>(pred, target, grad, squared, n,
                                              inv_n);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchReduceSum(const float* in, float* partial, float* out, int n,
                     float scale) {
  if (n <= 0) {
    CUDA_CHECK(cudaMemset(out, 0, sizeof(float)));
    return;
  }
  int blocks = BlockCount(n);
  if (blocks > kThreads) {
    blocks = kThreads;
  }
  if (blocks == 1) {
    ReduceSumKernel<<<1, kThreads>>>(in, out, n, scale);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  ReduceSumKernel<<<blocks, kThreads>>>(in, partial, n, 1.f);
  CUDA_CHECK(cudaGetLastError());
  ReduceSumKernel<<<1, kThreads>>>(partial, out, blocks, scale);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSumColumns(const float* data, float* out, int rows, int cols) {
  if (cols < 1 || cols > kMaxCols) {
    Fail(1, "внутренняя ошибка: ширина SumColumns");
  }
  SumColumnsKernel<<<cols, kThreads>>>(data, out, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchGather(const float* data_x, const float* data_y, const int* index,
                  float* x, float* y, int start, int n) {
  GatherKernel<<<BlockCount(n), kThreads>>>(data_x, data_y, index, x, y, start,
                                            n);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchGatherScaleOptimized(const float* data_x, const float* data_y,
                                const int* index, float* x, float* y, int start,
                                int n, float scale) {
  GatherScaleKernelOptimized<<<BlockCount(n), kThreads>>>(
      data_x, data_y, index, x, y, start, n, scale);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchLossReduceOptimized(const float* pred, const float* target,
                               float* grad, float* squared, float* partial,
                               float* loss, float* epoch_sum, int n) {
  const float inv_n = 1.f / static_cast<float>(n);
  if (n <= kThreads) {
    LossReduceKernelOptimized<<<1, kThreads>>>(pred, target, grad, squared,
                                               loss, epoch_sum, n, inv_n);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  LaunchLossGrad(pred, target, grad, squared, n);
  LaunchReduceSum(squared, partial, loss, n, 1.f);
  if (epoch_sum != nullptr) {
    LaunchAddScalar(epoch_sum, loss);
  }
}

void LaunchSgd(float* param, const float* grad, int n, float lr) {
  SgdKernel<<<BlockCount(n), kThreads>>>(param, grad, n, lr);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchAddScalar(float* acc, const float* value) {
  AddScalarKernel<<<1, 1>>>(acc, value);
  CUDA_CHECK(cudaGetLastError());
}
