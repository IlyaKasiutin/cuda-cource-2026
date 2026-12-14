#include "cuda_check.h"
#include "kernels.h"

namespace {

constexpr int kThreads = 256;

int BlockCount(int n) {
  int blocks = (n + kThreads - 1) / kThreads;
  if (blocks < 1) {
    return 1;
  }
  return blocks;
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
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      buf[tid] += buf[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[blockIdx.x] = buf[0] * scale;
  }
}

__global__ void SumColumnsKernel(const float* data, float* out, int rows,
                                 int cols) {
  __shared__ float buf[kThreads];
  const int col = blockIdx.x;
  const int tid = threadIdx.x;
  float sum = 0.f;
  for (int row = tid; row < rows; row += kThreads) {
    sum += data[row * cols + col];
  }
  buf[tid] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      buf[tid] += buf[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[col] = buf[0];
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
  CheckCuda(cudaGetLastError());
}

void LaunchAddBias(float* data, const float* bias, int rows, int cols) {
  const int total = rows * cols;
  AddBiasKernel<<<BlockCount(total), kThreads>>>(data, bias, cols, total);
  CheckCuda(cudaGetLastError());
}

void LaunchLossGrad(const float* pred, const float* target, float* grad,
                    float* squared, int n) {
  const float inv_n = 1.f / static_cast<float>(n);
  LossGradKernel<<<BlockCount(n), kThreads>>>(pred, target, grad, squared, n,
                                              inv_n);
  CheckCuda(cudaGetLastError());
}

void LaunchReduceSum(const float* in, float* partial, float* out, int n,
                     float scale) {
  if (n <= 0) {
    CheckCuda(cudaMemset(out, 0, sizeof(float)));
    return;
  }
  int blocks = BlockCount(n);
  if (blocks > kThreads) {
    blocks = kThreads;
  }
  if (blocks == 1) {
    ReduceSumKernel<<<1, kThreads>>>(in, out, n, scale);
    CheckCuda(cudaGetLastError());
    return;
  }
  ReduceSumKernel<<<blocks, kThreads>>>(in, partial, n, 1.f);
  CheckCuda(cudaGetLastError());
  ReduceSumKernel<<<1, kThreads>>>(partial, out, blocks, scale);
  CheckCuda(cudaGetLastError());
}

void LaunchSumColumns(const float* data, float* out, int rows, int cols) {
  SumColumnsKernel<<<cols, kThreads>>>(data, out, rows, cols);
  CheckCuda(cudaGetLastError());
}

void LaunchSgd(float* param, const float* grad, int n, float lr) {
  SgdKernel<<<BlockCount(n), kThreads>>>(param, grad, n, lr);
  CheckCuda(cudaGetLastError());
}

void LaunchAddScalar(float* acc, const float* value) {
  AddScalarKernel<<<1, 1>>>(acc, value);
  CheckCuda(cudaGetLastError());
}
