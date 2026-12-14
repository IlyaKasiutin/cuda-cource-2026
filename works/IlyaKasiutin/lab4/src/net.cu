#include <cmath>
#include <cstddef>
#include <random>

#include "kernels.h"
#include "net.h"

namespace {

constexpr int kW1 = 0;
constexpr int kB1 = Net::kHidden;
constexpr int kW2 = Net::kHidden * 2;
constexpr int kB2 = Net::kHidden * 3;
constexpr float kInvPi = 0.3183098861837907f;

float* AllocFloats(int count) {
  float* ptr = nullptr;
  CheckCuda(cudaMalloc(&ptr, static_cast<std::size_t>(count) * sizeof(float)));
  return ptr;
}

void FreeFloats(float*& ptr) {
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

// Row-major C(rows, cols) = A(rows, k) * B(k, cols). cuBLAS stores columns.
void GemmRow(cublasHandle_t handle, const float* a, const float* b, float* c,
             int rows, int k, int cols) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CheckCublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, k,
                          &alpha, b, cols, a, k, &beta, c, cols));
}

// grad[j] = sum_i left[i] * rows[i, j], rows is (batch, width).
void GradFromRows(cublasHandle_t handle, const float* left, const float* rows,
                  float* grad, int batch, int width) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CheckCublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 1, width, batch,
                          &alpha, left, 1, rows, width, &beta, grad, 1));
}

void ActivationForward(cudnnHandle_t handle, cudnnActivationDescriptor_t act,
                       cudnnTensorDescriptor_t desc, const float* z, float* h) {
  const float one = 1.f;
  const float zero = 0.f;
  CheckCudnn(
      cudnnActivationForward(handle, act, &one, desc, z, &zero, desc, h));
}

void ActivationBackward(cudnnHandle_t handle, cudnnActivationDescriptor_t act,
                        cudnnTensorDescriptor_t desc, const float* h,
                        const float* dh, const float* z, float* dz) {
  const float one = 1.f;
  const float zero = 0.f;
  CheckCudnn(cudnnActivationBackward(handle, act, &one, desc, h, desc, dh, desc,
                                     z, &zero, desc, dz));
}

float ReadDevice(const float* ptr) {
  float value = 0.f;
  CheckCuda(cudaMemcpy(&value, ptr, sizeof(float), cudaMemcpyDeviceToHost));
  return value;
}

}  // namespace

Net::Net(int max_batch) : max_batch_(max_batch) {
  if (max_batch < 1) {
    Fail(2, "batch должен быть положительным");
  }
  CheckCublas(cublasCreate(&cublas_));
  CheckCudnn(cudnnCreate(&cudnn_));
  CheckCudnn(cudnnCreateActivationDescriptor(&act_));
  CheckCudnn(cudnnSetActivationDescriptor(act_, CUDNN_ACTIVATION_TANH,
                                          CUDNN_PROPAGATE_NAN, 0.0));
  CheckCudnn(cudnnCreateTensorDescriptor(&hidden_));
  d_params_ = AllocFloats(kParams);
  d_grads_ = AllocFloats(kParams);
  d_loss_ = AllocFloats(1);
  d_partial_ = AllocFloats(256);
  d_epoch_sum_ = AllocFloats(1);
  AllocWorkspace();
}

Net::~Net() {
  FreeWorkspace();
  FreeFloats(d_epoch_sum_);
  FreeFloats(d_partial_);
  FreeFloats(d_loss_);
  FreeFloats(d_grads_);
  FreeFloats(d_params_);
  if (hidden_ != nullptr) {
    cudnnDestroyTensorDescriptor(hidden_);
  }
  if (act_ != nullptr) {
    cudnnDestroyActivationDescriptor(act_);
  }
  if (cudnn_ != nullptr) {
    cudnnDestroy(cudnn_);
  }
  if (cublas_ != nullptr) {
    cublasDestroy(cublas_);
  }
}

void Net::AllocWorkspace() {
  const int hidden = max_batch_ * kHidden;
  d_x_raw_ = AllocFloats(max_batch_);
  d_x_ = AllocFloats(max_batch_);
  d_y_ = AllocFloats(max_batch_);
  d_z_ = AllocFloats(hidden);
  d_h_ = AllocFloats(hidden);
  d_p_ = AllocFloats(max_batch_);
  d_sq_ = AllocFloats(max_batch_);
  d_dp_ = AllocFloats(max_batch_);
  d_dh_ = AllocFloats(hidden);
  d_dz_ = AllocFloats(hidden);
}

void Net::FreeWorkspace() {
  FreeFloats(d_dz_);
  FreeFloats(d_dh_);
  FreeFloats(d_dp_);
  FreeFloats(d_sq_);
  FreeFloats(d_p_);
  FreeFloats(d_h_);
  FreeFloats(d_z_);
  FreeFloats(d_y_);
  FreeFloats(d_x_);
  FreeFloats(d_x_raw_);
}

void Net::RecreateWorkspace() {
  FreeWorkspace();
  AllocWorkspace();
}

void Net::BindBatch(int n) {
  if (n == bound_) {
    return;
  }
  CheckCudnn(cudnnSetTensor4dDescriptor(hidden_, CUDNN_TENSOR_NCHW,
                                        CUDNN_DATA_FLOAT, n, kHidden, 1, 1));
  bound_ = n;
}

void Net::Upload(const float* x, const float* y, int n) {
  if (n < 1 || n > max_batch_) {
    Fail(2, "размер батча вне диапазона");
  }
  batch_ = n;
  BindBatch(n);
  CheckCuda(cudaMemcpy(d_x_raw_, x, static_cast<std::size_t>(n) * sizeof(float),
                       cudaMemcpyHostToDevice));
  if (y != nullptr) {
    CheckCuda(cudaMemcpy(d_y_, y, static_cast<std::size_t>(n) * sizeof(float),
                         cudaMemcpyHostToDevice));
  }
}

void Net::Forward() {
  LaunchScale(d_x_raw_, d_x_, batch_, kInvPi);
  GemmRow(cublas_, d_x_, d_params_ + kW1, d_z_, batch_, 1, kHidden);
  LaunchAddBias(d_z_, d_params_ + kB1, batch_, kHidden);
  ActivationForward(cudnn_, act_, hidden_, d_z_, d_h_);
  GemmRow(cublas_, d_h_, d_params_ + kW2, d_p_, batch_, kHidden, 1);
  LaunchAddBias(d_p_, d_params_ + kB2, batch_, 1);
}

void Net::Loss() {
  LaunchLossGrad(d_p_, d_y_, d_dp_, d_sq_, batch_);
  LaunchReduceSum(d_sq_, d_partial_, d_loss_, batch_, 1.f);
}

void Net::BackwardGrads() {
  GradFromRows(cublas_, d_dp_, d_h_, d_grads_ + kW2, batch_, kHidden);
  LaunchSumColumns(d_dp_, d_grads_ + kB2, batch_, 1);
  GemmRow(cublas_, d_dp_, d_params_ + kW2, d_dh_, batch_, 1, kHidden);
  ActivationBackward(cudnn_, act_, hidden_, d_h_, d_dh_, d_z_, d_dz_);
  GradFromRows(cublas_, d_x_, d_dz_, d_grads_ + kW1, batch_, kHidden);
  LaunchSumColumns(d_dz_, d_grads_ + kB1, batch_, kHidden);
}

void Net::Sgd(float lr) { LaunchSgd(d_params_, d_grads_, kParams, lr); }

void Net::ZeroEpochSum() {
  CheckCuda(cudaMemset(d_epoch_sum_, 0, sizeof(float)));
}

void Net::AccumulateSquares() { LaunchAddScalar(d_epoch_sum_, d_loss_); }

void Net::CopyWeightsFrom(const std::vector<float>& weights) {
  if (static_cast<int>(weights.size()) != kParams) {
    Fail(1, "внутренняя ошибка: число весов");
  }
  CheckCuda(cudaMemcpy(d_params_, weights.data(), kParams * sizeof(float),
                       cudaMemcpyHostToDevice));
}

void Net::CopyWeightsTo(std::vector<float>& weights) const {
  weights.resize(kParams);
  CheckCuda(cudaMemcpy(weights.data(), d_params_, kParams * sizeof(float),
                       cudaMemcpyDeviceToHost));
}

void Net::CopyGradsTo(std::vector<float>& grads) const {
  grads.resize(kParams);
  CheckCuda(cudaMemcpy(grads.data(), d_grads_, kParams * sizeof(float),
                       cudaMemcpyDeviceToHost));
}

void Net::DownloadPred(float* host) const {
  CheckCuda(cudaMemcpy(host, d_p_,
                       static_cast<std::size_t>(batch_) * sizeof(float),
                       cudaMemcpyDeviceToHost));
}

float Net::ReadLossSum() const { return ReadDevice(d_loss_); }

float Net::ReadEpochSum() const { return ReadDevice(d_epoch_sum_); }

void InitWeights(std::vector<float>& weights, unsigned seed) {
  weights.assign(Net::kParams, 0.f);
  std::mt19937 rng(seed);
  const float limit = std::sqrt(6.f / static_cast<float>(1 + Net::kHidden));
  std::uniform_real_distribution<float> dist(-limit, limit);
  for (int i = 0; i < Net::kHidden; ++i) {
    weights[static_cast<std::size_t>(kW1 + i)] = dist(rng);
    weights[static_cast<std::size_t>(kW2 + i)] = dist(rng);
  }
}
