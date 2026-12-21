#include <cfloat>

#include "cuda_check.h"
#include "device_buffer.h"
#include "kernels.h"

namespace {

constexpr int kThreads = 256;
constexpr int kScanItems = 256;
constexpr int kScanThreads = 128;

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

__device__ void MaxBlock(float* s) {
  const int tid = threadIdx.x;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s[tid] = fmaxf(s[tid], s[tid + stride]);
    }
    __syncthreads();
  }
}

__global__ void AddBiasKernel(float* data, const float* bias, int cols,
                              int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    data[i] += bias[i % cols];
  }
}

__global__ void SgdKernel(float* param, const float* grad, int n, float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    param[i] -= lr * grad[i];
  }
}

__global__ void SumRowsKernel(const float* data, float* out, int rows,
                              int cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) {
    return;
  }
  float sum = 0.f;
  for (int row = 0; row < rows; ++row) {
    sum += data[row * cols + col];
  }
  out[col] = sum;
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

__global__ void PackNormKernel(const unsigned char* images, float* out, int n,
                               const float* mean, const float* stdev) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n * 3 * 32 * 32;
  if (i >= total) {
    return;
  }
  const int pix = i % (32 * 32);
  const int chan = (i / (32 * 32)) % 3;
  const int sample = i / (3 * 32 * 32);
  const int src = sample * 3 * 32 * 32 + chan * 32 * 32 + pix;
  const float value = images[src] / 255.f;
  out[i] = (value - mean[chan]) / stdev[chan];
}

__global__ void LayerNormKernel(const float* x, const float* gamma,
                                const float* beta, float* y, float* mean,
                                float* inv_std, float* xhat, int cols,
                                float eps) {
  __shared__ float buf[kThreads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xr = x + row * cols;
  float sum = 0.f;
  for (int j = tid; j < cols; j += kThreads) {
    sum += xr[j];
  }
  buf[tid] = sum;
  SumBlock(buf);
  const float mu = buf[0] / static_cast<float>(cols);
  __syncthreads();
  float var_sum = 0.f;
  for (int j = tid; j < cols; j += kThreads) {
    const float d = xr[j] - mu;
    var_sum += d * d;
  }
  buf[tid] = var_sum;
  SumBlock(buf);
  const float inv = rsqrtf(buf[0] / static_cast<float>(cols) + eps);
  __syncthreads();
  if (tid == 0) {
    mean[row] = mu;
    inv_std[row] = inv;
  }
  for (int j = tid; j < cols; j += kThreads) {
    const float hat = (xr[j] - mu) * inv;
    xhat[row * cols + j] = hat;
    y[row * cols + j] = gamma[j] * hat + beta[j];
  }
}

__global__ void LayerNormBackwardKernel(const float* dy, const float* xhat,
                                        const float* inv_std,
                                        const float* gamma, float* dx,
                                        int cols) {
  __shared__ float buf[kThreads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  float sum_dxhat = 0.f;
  float sum_dxhat_xhat = 0.f;
  for (int j = tid; j < cols; j += kThreads) {
    const float dxhat = dy[row * cols + j] * gamma[j];
    sum_dxhat += dxhat;
    sum_dxhat_xhat += dxhat * xhat[row * cols + j];
  }
  buf[tid] = sum_dxhat;
  SumBlock(buf);
  const float mean_dxhat = buf[0] / static_cast<float>(cols);
  __syncthreads();
  buf[tid] = sum_dxhat_xhat;
  SumBlock(buf);
  const float mean_dxhat_xhat = buf[0] / static_cast<float>(cols);
  __syncthreads();
  const float inv = inv_std[row];
  for (int j = tid; j < cols; j += kThreads) {
    const float dxhat = dy[row * cols + j] * gamma[j];
    const float hat = xhat[row * cols + j];
    dx[row * cols + j] = inv * (dxhat - mean_dxhat - hat * mean_dxhat_xhat);
  }
}

__global__ void LayerNormParamGradKernel(const float* dy, const float* xhat,
                                         float* dgamma, float* dbeta, int rows,
                                         int cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) {
    return;
  }
  float dg = 0.f;
  float db = 0.f;
  for (int row = 0; row < rows; ++row) {
    const float g = dy[row * cols + col];
    dg += g * xhat[row * cols + col];
    db += g;
  }
  dgamma[col] = dg;
  dbeta[col] = db;
}

__device__ void LoadRowMax(const float* zr, int cols, float* buf) {
  const int tid = threadIdx.x;
  float local = -FLT_MAX;
  for (int j = tid; j < cols; j += kThreads) {
    local = fmaxf(local, zr[j]);
  }
  buf[tid] = local;
  MaxBlock(buf);
}

__global__ void SoftmaxCeKernel(const float* logits, const int* labels,
                                float* losses, float* dlogits, int cols,
                                float inv_n) {
  __shared__ float buf[kThreads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* zr = logits + row * cols;
  LoadRowMax(zr, cols, buf);
  const float maxv = buf[0];
  __syncthreads();
  float sum = 0.f;
  for (int j = tid; j < cols; j += kThreads) {
    sum += expf(zr[j] - maxv);
  }
  buf[tid] = sum;
  SumBlock(buf);
  const float sum_exp = buf[0];
  __syncthreads();
  const int label = labels[row];
  if (tid == 0) {
    losses[row] = -(zr[label] - maxv - logf(sum_exp));
  }
  if (dlogits == nullptr) {
    return;
  }
  for (int j = tid; j < cols; j += kThreads) {
    const float prob = expf(zr[j] - maxv) / sum_exp;
    const float truth = j == label ? 1.f : 0.f;
    dlogits[row * cols + j] = (prob - truth) * inv_n;
  }
}

__global__ void ArgMaxKernel(const float* logits, int* pred, int cols) {
  const int row = blockIdx.x;
  const float* zr = logits + row * cols;
  int best = 0;
  float best_v = zr[0];
  for (int j = 1; j < cols; ++j) {
    if (zr[j] > best_v) {
      best_v = zr[j];
      best = j;
    }
  }
  pred[row] = best;
}

__global__ void ErrorMaskKernel(const int* pred, const int* labels, int* mask,
                                int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    mask[i] = pred[i] != labels[i] ? 1 : 0;
  }
}

__global__ void ScanBlockKernel(const int* in, int* out, int* block_sums,
                                int n) {
  __shared__ int s[kScanItems];
  const int t = threadIdx.x;
  const int base = blockIdx.x * kScanItems;
  const int i0 = base + 2 * t;
  const int i1 = i0 + 1;
  s[2 * t] = i0 < n ? in[i0] : 0;
  s[2 * t + 1] = i1 < n ? in[i1] : 0;
  __syncthreads();
  for (int stride = 1; stride < kScanItems; stride *= 2) {
    const int right = (t + 1) * 2 * stride - 1;
    if (right < kScanItems) {
      s[right] += s[right - stride];
    }
    __syncthreads();
  }
  if (t == 0) {
    if (block_sums != nullptr) {
      block_sums[blockIdx.x] = s[kScanItems - 1];
    }
    s[kScanItems - 1] = 0;
  }
  __syncthreads();
  for (int stride = kScanItems / 2; stride > 0; stride /= 2) {
    const int right = (t + 1) * 2 * stride - 1;
    if (right < kScanItems) {
      const int left = right - stride;
      const int left_sum = s[left];
      s[left] = s[right];
      s[right] += left_sum;
    }
    __syncthreads();
  }
  if (i0 < n) {
    out[i0] = s[2 * t];
  }
  if (i1 < n) {
    out[i1] = s[2 * t + 1];
  }
}

__global__ void AddOffsetsKernel(int* data, const int* offsets, int n) {
  const int i = blockIdx.x * kScanItems + threadIdx.x;
  if (i < n) {
    data[i] += offsets[blockIdx.x];
  }
}

__global__ void ScanLengthKernel(const int* scan, const int* mask, int* length,
                                 int n) {
  if (n <= 0) {
    *length = 0;
    return;
  }
  *length = scan[n - 1] + mask[n - 1];
}

__global__ void AddScalarKernel(float* acc, const float* value) {
  if (threadIdx.x == 0) {
    *acc += *value;
  }
}

__global__ void ScatterKernel(const int* mask, const int* scan, int* out,
                              int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && mask[i] != 0) {
    out[scan[i]] = i;
  }
}

void ExclusiveScanImpl(const int* in, int* out, int n) {
  if (n <= 0) {
    return;
  }
  const int blocks = (n + kScanItems - 1) / kScanItems;
  DeviceBuffer<int> sums(static_cast<std::size_t>(blocks));
  ScanBlockKernel<<<blocks, kScanThreads>>>(in, out, sums.data, n);
  CUDA_CHECK(cudaGetLastError());
  if (blocks == 1) {
    return;
  }
  DeviceBuffer<int> offsets(static_cast<std::size_t>(blocks));
  ExclusiveScanImpl(sums.data, offsets.data, blocks);
  AddOffsetsKernel<<<blocks, kScanItems>>>(out, offsets.data, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void LaunchAddBias(float* data, const float* bias, int rows, int cols) {
  const int total = rows * cols;
  AddBiasKernel<<<BlockCount(total), kThreads>>>(data, bias, cols, total);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSgd(float* param, const float* grad, int n, float lr) {
  SgdKernel<<<BlockCount(n), kThreads>>>(param, grad, n, lr);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSumRows(const float* data, float* out, int rows, int cols) {
  SumRowsKernel<<<BlockCount(cols), kThreads>>>(data, out, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchAddScalar(float* acc, const float* value) {
  AddScalarKernel<<<1, 1>>>(acc, value);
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

void LaunchPackNorm(const unsigned char* images, float* out, int n,
                    const float* mean, const float* stdev) {
  const int total = n * 3 * 32 * 32;
  PackNormKernel<<<BlockCount(total), kThreads>>>(images, out, n, mean, stdev);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchLayerNorm(const float* x, const float* gamma, const float* beta,
                     float* y, float* mean, float* inv_std, float* xhat,
                     int rows, int cols, float eps) {
  LayerNormKernel<<<rows, kThreads>>>(x, gamma, beta, y, mean, inv_std, xhat,
                                      cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchLayerNormBackward(const float* dy, const float* xhat,
                             const float* inv_std, const float* gamma,
                             float* dx, int rows, int cols) {
  LayerNormBackwardKernel<<<rows, kThreads>>>(dy, xhat, inv_std, gamma, dx,
                                              cols);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchLayerNormParamGrad(const float* dy, const float* xhat, float* dgamma,
                              float* dbeta, int rows, int cols) {
  LayerNormParamGradKernel<<<BlockCount(cols), kThreads>>>(dy, xhat, dgamma,
                                                           dbeta, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSoftmaxCe(const float* logits, const int* labels, float* losses,
                     float* dlogits, int rows, int cols, float inv_n) {
  SoftmaxCeKernel<<<rows, kThreads>>>(logits, labels, losses, dlogits, cols,
                                      inv_n);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchArgMax(const float* logits, int* pred, int rows, int cols) {
  ArgMaxKernel<<<rows, 1>>>(logits, pred, cols);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchErrorMask(const int* pred, const int* labels, int* mask, int n) {
  if (n <= 0) {
    return;
  }
  ErrorMaskKernel<<<BlockCount(n), kThreads>>>(pred, labels, mask, n);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchExclusiveScan(const int* in, int* out, int n) {
  ExclusiveScanImpl(in, out, n);
}

int CompactFromMask(const int* mask, int* indices, int n) {
  if (n <= 0) {
    return 0;
  }
  DeviceBuffer<int> scan(static_cast<std::size_t>(n));
  DeviceBuffer<int> length(1);
  LaunchExclusiveScan(mask, scan.data, n);
  ScanLengthKernel<<<1, 1>>>(scan.data, mask, length.data, n);
  CUDA_CHECK(cudaGetLastError());
  int host_len = 0;
  CUDA_CHECK(
      cudaMemcpy(&host_len, length.data, sizeof(int), cudaMemcpyDeviceToHost));
  if (host_len > 0) {
    ScatterKernel<<<BlockCount(n), kThreads>>>(mask, scan.data, indices, n);
    CUDA_CHECK(cudaGetLastError());
  }
  return host_len;
}
