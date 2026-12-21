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
constexpr float Pi = 3.14159265358979323846f;

// Row-major C(rows, cols) = A(rows, k) * B(k, cols). cuBLAS stores columns.
void GemmRow(cublasHandle_t handle, const float* a, const float* b, float* c,
             int rows, int k, int cols) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, k,
                           &alpha, b, cols, a, k, &beta, c, cols));
}

// grad[j] = sum_i left[i] * rows[i, j], rows is (batch, width).
void GradFromRows(cublasHandle_t handle, const float* left, const float* rows,
                  float* grad, int batch, int width) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 1, width, batch,
                           &alpha, left, 1, rows, width, &beta, grad, 1));
}

void ActivationForward(cudnnHandle_t handle, cudnnActivationDescriptor_t act,
                       cudnnTensorDescriptor_t desc, const float* z, float* h) {
  const float one = 1.f;
  const float zero = 0.f;
  CUDNN_CHECK(
      cudnnActivationForward(handle, act, &one, desc, z, &zero, desc, h));
}

void ActivationBackward(cudnnHandle_t handle, cudnnActivationDescriptor_t act,
                        cudnnTensorDescriptor_t desc, const float* h,
                        const float* dh, const float* z, float* dz) {
  const float one = 1.f;
  const float zero = 0.f;
  CUDNN_CHECK(cudnnActivationBackward(handle, act, &one, desc, h, desc, dh,
                                      desc, z, &zero, desc, dz));
}

float ReadDevice(const float* ptr) {
  float value = 0.f;
  CUDA_CHECK(cudaMemcpy(&value, ptr, sizeof(float), cudaMemcpyDeviceToHost));
  return value;
}

}  // namespace

Net::Net(int max_batch) : max_batch_(max_batch) {
  if (max_batch < 1) {
    Fail(2, "batch должен быть положительным");
  }
  CUBLAS_CHECK(cublasCreate(&cublas_));
  CUDNN_CHECK(cudnnCreate(&cudnn_));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&act_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(act_, CUDNN_ACTIVATION_TANH,
                                           CUDNN_PROPAGATE_NAN, 0.0));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&hidden_));
  d_params_.Reset(kParams);
  d_grads_.Reset(kParams);
  d_loss_.Reset(1);
  d_partial_.Reset(256);
  d_epoch_sum_.Reset(1);
  AllocWorkspace();
}

Net::~Net() {
  FreeWorkspace();
  d_index_.Free();
  d_data_y_.Free();
  d_data_x_.Free();
  d_epoch_sum_.Free();
  d_partial_.Free();
  d_loss_.Free();
  d_grads_.Free();
  d_params_.Free();
  if (hidden_ != nullptr) {
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(hidden_));
  }
  if (act_ != nullptr) {
    CUDNN_CHECK(cudnnDestroyActivationDescriptor(act_));
  }
  if (cudnn_ != nullptr) {
    CUDNN_CHECK(cudnnDestroy(cudnn_));
  }
  if (cublas_ != nullptr) {
    CUBLAS_CHECK(cublasDestroy(cublas_));
  }
}

void Net::AllocWorkspace() {
  const int hidden = max_batch_ * kHidden;
  d_x_raw_.Reset(static_cast<std::size_t>(max_batch_));
  d_x_.Reset(static_cast<std::size_t>(max_batch_));
  d_y_.Reset(static_cast<std::size_t>(max_batch_));
  d_z_.Reset(static_cast<std::size_t>(hidden));
  d_h_.Reset(static_cast<std::size_t>(hidden));
  d_p_.Reset(static_cast<std::size_t>(max_batch_));
  d_sq_.Reset(static_cast<std::size_t>(max_batch_));
  d_dp_.Reset(static_cast<std::size_t>(max_batch_));
  d_dh_.Reset(static_cast<std::size_t>(hidden));
  d_dz_.Reset(static_cast<std::size_t>(hidden));
}

void Net::FreeWorkspace() {
  d_dz_.Free();
  d_dh_.Free();
  d_dp_.Free();
  d_sq_.Free();
  d_p_.Free();
  d_h_.Free();
  d_z_.Free();
  d_y_.Free();
  d_x_.Free();
  d_x_raw_.Free();
}

void Net::RecreateWorkspace() {
  FreeWorkspace();
  AllocWorkspace();
}

void Net::BindBatch(int n) {
  if (n == bound_) {
    return;
  }
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(hidden_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, kHidden, 1, 1));
  bound_ = n;
}

void Net::Upload(const float* x, const float* y, int n) {
  if (n < 1 || n > max_batch_) {
    Fail(2, "размер батча вне диапазона");
  }
  batch_ = n;
  input_scaled_ = false;
  BindBatch(n);
  CUDA_CHECK(cudaMemcpy(d_x_raw_.data, x,
                        static_cast<std::size_t>(n) * sizeof(float),
                        cudaMemcpyHostToDevice));
  if (y != nullptr) {
    CUDA_CHECK(cudaMemcpy(d_y_.data, y,
                          static_cast<std::size_t>(n) * sizeof(float),
                          cudaMemcpyHostToDevice));
  }
}

void Net::UploadDataset(const float* x, const float* y, int n) {
  if (n < 1) {
    Fail(2, "пустой обучающий набор");
  }
  data_n_ = n;
  d_data_x_.Reset(static_cast<std::size_t>(n));
  d_data_y_.Reset(static_cast<std::size_t>(n));
  d_index_.Reset(static_cast<std::size_t>(n));
  CUDA_CHECK(cudaMemcpy(d_data_x_.data, x,
                        static_cast<std::size_t>(n) * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_data_y_.data, y,
                        static_cast<std::size_t>(n) * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Net::UploadIndex(const int* index, int n) {
  if (n != data_n_ || d_index_.data == nullptr) {
    Fail(1, "внутренняя ошибка: индекс эпохи");
  }
  CUDA_CHECK(cudaMemcpy(d_index_.data, index,
                        static_cast<std::size_t>(n) * sizeof(int),
                        cudaMemcpyHostToDevice));
}

void Net::GatherBatch(int start, int count) {
  if (count < 1 || count > max_batch_ || start < 0 || start + count > data_n_) {
    Fail(2, "размер батча вне диапазона");
  }
  batch_ = count;
  input_scaled_ = true;
  BindBatch(count);
  LaunchGatherScale(d_data_x_.data, d_data_y_.data, d_index_.data, d_x_.data,
                    d_y_.data, start, count, 1.0f / Pi);
}

void Net::Forward() {
  if (!input_scaled_) {
    LaunchScale(d_x_raw_.data, d_x_.data, batch_, 1.0 / Pi);
  }
  GemmRow(cublas_, d_x_.data, d_params_.data + kW1, d_z_.data, batch_, 1,
          kHidden);
  LaunchAddBias(d_z_.data, d_params_.data + kB1, batch_, kHidden);
  ActivationForward(cudnn_, act_, hidden_, d_z_.data, d_h_.data);
  GemmRow(cublas_, d_h_.data, d_params_.data + kW2, d_p_.data, batch_, kHidden,
          1);
  LaunchAddBias(d_p_.data, d_params_.data + kB2, batch_, 1);
}

void Net::Loss() {
  LaunchLossReduce(d_p_.data, d_y_.data, d_dp_.data, d_sq_.data,
                   d_partial_.data, d_loss_.data, nullptr, batch_);
}

void Net::LossAccum() {
  LaunchLossReduce(d_p_.data, d_y_.data, d_dp_.data, d_sq_.data,
                   d_partial_.data, d_loss_.data, d_epoch_sum_.data, batch_);
}

void Net::BackwardGrads() {
  GradFromRows(cublas_, d_dp_.data, d_h_.data, d_grads_.data + kW2, batch_,
               kHidden);
  LaunchSumColumns(d_dp_.data, d_grads_.data + kB2, batch_, 1);
  GemmRow(cublas_, d_dp_.data, d_params_.data + kW2, d_dh_.data, batch_, 1,
          kHidden);
  ActivationBackward(cudnn_, act_, hidden_, d_h_.data, d_dh_.data, d_z_.data,
                     d_dz_.data);
  GradFromRows(cublas_, d_x_.data, d_dz_.data, d_grads_.data + kW1, batch_,
               kHidden);
  LaunchSumColumns(d_dz_.data, d_grads_.data + kB1, batch_, kHidden);
}

void Net::Sgd(float lr) {
  LaunchSgd(d_params_.data, d_grads_.data, kParams, lr);
}

void Net::ZeroEpochSum() {
  CUDA_CHECK(cudaMemset(d_epoch_sum_.data, 0, sizeof(float)));
}

void Net::AccumulateSquares() {
  LaunchAddScalar(d_epoch_sum_.data, d_loss_.data);
}

void Net::CopyWeightsFrom(const std::vector<float>& weights) {
  if (static_cast<int>(weights.size()) != kParams) {
    Fail(1, "внутренняя ошибка: число весов");
  }
  CUDA_CHECK(cudaMemcpy(d_params_.data, weights.data(), kParams * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Net::CopyWeightsTo(std::vector<float>& weights) const {
  weights.resize(kParams);
  CUDA_CHECK(cudaMemcpy(weights.data(), d_params_.data, kParams * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

void Net::CopyGradsTo(std::vector<float>& grads) const {
  grads.resize(kParams);
  CUDA_CHECK(cudaMemcpy(grads.data(), d_grads_.data, kParams * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

void Net::DownloadPred(float* host) const {
  CUDA_CHECK(cudaMemcpy(host, d_p_.data,
                        static_cast<std::size_t>(batch_) * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

float Net::ReadLossSum() const { return ReadDevice(d_loss_.data); }

float Net::ReadEpochSum() const { return ReadDevice(d_epoch_sum_.data); }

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
