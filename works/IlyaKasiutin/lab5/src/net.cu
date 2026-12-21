#include <cmath>
#include <random>
#include <vector>

#include "kernels.h"
#include "net.h"

namespace {

constexpr int kOffC1W = 0;
constexpr int kOffC1B = kOffC1W + Net::kC1W;
constexpr int kOffC2W = kOffC1B + Net::kC1B;
constexpr int kOffC2B = kOffC2W + Net::kC2W;
constexpr int kOffC3W = kOffC2B + Net::kC2B;
constexpr int kOffC3B = kOffC3W + Net::kC3W;
constexpr int kOffC4W = kOffC3B + Net::kC3B;
constexpr int kOffC4B = kOffC4W + Net::kC4W;
constexpr int kOffC5W = kOffC4B + Net::kC4B;
constexpr int kOffC5B = kOffC5W + Net::kC5W;
constexpr int kOffF1W = kOffC5B + Net::kC5B;
constexpr int kOffF1B = kOffF1W + Net::kF1W;
constexpr int kOffGamma = kOffF1B + Net::kF1B;
constexpr int kOffBeta = kOffGamma + Net::kGamma;
constexpr int kOffF2W = kOffBeta + Net::kBeta;
constexpr int kOffF2B = kOffF2W + Net::kF2W;
constexpr int kOffF3W = kOffF2B + Net::kF2B;
constexpr int kOffF3B = kOffF3W + Net::kF3W;

constexpr int kConvInC[5] = {3, 64, 192, 384, 256};
constexpr int kConvOutC[5] = {64, 192, 384, 256, 256};
constexpr int kConvK[5] = {3, 5, 3, 3, 3};
constexpr int kConvPad[5] = {1, 2, 1, 1, 1};
constexpr int kConvInH[5] = {32, 16, 8, 8, 8};
constexpr int kPoolC[3] = {64, 192, 256};
constexpr int kPoolInH[3] = {32, 16, 8};

int ConvWOffset(int layer) {
  const int offs[5] = {kOffC1W, kOffC2W, kOffC3W, kOffC4W, kOffC5W};
  return offs[layer];
}

int ConvBOffset(int layer) {
  const int offs[5] = {kOffC1B, kOffC2B, kOffC3B, kOffC4B, kOffC5B};
  return offs[layer];
}

void GemmRow(cublasHandle_t handle, const float* a, const float* b, float* c,
             int rows, int k, int cols) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, k,
                           &alpha, b, cols, a, k, &beta, c, cols));
}

void GemmAtB(cublasHandle_t handle, const float* a, const float* b, float* c,
             int rows, int k, int cols) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, cols, rows, k,
                           &alpha, b, cols, a, rows, &beta, c, cols));
}

void GemmABt(cublasHandle_t handle, const float* a, const float* b, float* c,
             int rows, int k, int cols) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, k,
                           &alpha, b, k, a, k, &beta, c, cols));
}

void SetTensor(cudnnTensorDescriptor_t desc, int n, int c, int h, int w) {
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, c, h, w));
}

void FillNormal(std::vector<float>& weights, int offset, int count, float std,
                std::mt19937& rng) {
  std::normal_distribution<float> dist(0.f, std);
  for (int i = 0; i < count; ++i) {
    weights[static_cast<std::size_t>(offset + i)] = dist(rng);
  }
}

float ReadDevice(const float* ptr) {
  float value = 0.f;
  CUDA_CHECK(cudaMemcpy(&value, ptr, sizeof(float), cudaMemcpyDeviceToHost));
  return value;
}

}  // namespace

int ParamOffsetC1W() { return kOffC1W; }
int ParamOffsetGamma() { return kOffGamma; }
int ParamOffsetF3W() { return kOffF3W; }

Net::Net(int max_batch) : max_batch_(max_batch) {
  if (max_batch < 1) {
    Fail(2, "batch должен быть положительным");
  }
  CUBLAS_CHECK(cublasCreate(&cublas_));
  CUDNN_CHECK(cudnnCreate(&cudnn_));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&act_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(act_, CUDNN_ACTIVATION_RELU,
                                           CUDNN_PROPAGATE_NAN, 0.0));
  CUDNN_CHECK(cudnnCreatePoolingDescriptor(&pool_));
  CUDNN_CHECK(cudnnSetPooling2dDescriptor(
      pool_, CUDNN_POOLING_MAX, CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
  CreateDescriptors();
  d_params_.Reset(static_cast<std::size_t>(kParams));
  d_grads_.Reset(static_cast<std::size_t>(kParams));
  d_loss_.Reset(1);
  d_partial_.Reset(256);
  d_epoch_.Reset(1);
  d_norm_mean_.Reset(3);
  d_norm_std_.Reset(3);
  AllocWorkspace();
  QueryWorkspace();
}

Net::~Net() {
  FreeWorkspace();
  d_workspace_.Free();
  d_norm_std_.Free();
  d_norm_mean_.Free();
  d_epoch_.Free();
  d_partial_.Free();
  d_loss_.Free();
  d_grads_.Free();
  d_params_.Free();
  DestroyDescriptors();
  if (pool_ != nullptr) {
    CUDNN_CHECK(cudnnDestroyPoolingDescriptor(pool_));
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

void Net::CreateDescriptors() {
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&x_desc_));
  for (int i = 0; i < 5; ++i) {
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_[i]));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&filter_[i]));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&bias_[i]));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&c_desc_[i]));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        conv_[i], kConvPad[i], kConvPad[i], 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
        CUDNN_DATA_FLOAT));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(filter_[i], CUDNN_DATA_FLOAT,
                                           CUDNN_TENSOR_NCHW, kConvOutC[i],
                                           kConvInC[i], kConvK[i], kConvK[i]));
    SetTensor(bias_[i], 1, kConvOutC[i], 1, 1);
  }
  for (int i = 0; i < 3; ++i) {
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&p_desc_[i]));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&fc_desc_[i]));
  }
}

void Net::DestroyDescriptors() {
  for (int i = 0; i < 3; ++i) {
    if (fc_desc_[i] != nullptr) {
      CUDNN_CHECK(cudnnDestroyTensorDescriptor(fc_desc_[i]));
    }
    if (p_desc_[i] != nullptr) {
      CUDNN_CHECK(cudnnDestroyTensorDescriptor(p_desc_[i]));
    }
  }
  for (int i = 0; i < 5; ++i) {
    if (c_desc_[i] != nullptr) {
      CUDNN_CHECK(cudnnDestroyTensorDescriptor(c_desc_[i]));
    }
    if (bias_[i] != nullptr) {
      CUDNN_CHECK(cudnnDestroyTensorDescriptor(bias_[i]));
    }
    if (filter_[i] != nullptr) {
      CUDNN_CHECK(cudnnDestroyFilterDescriptor(filter_[i]));
    }
    if (conv_[i] != nullptr) {
      CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_[i]));
    }
  }
  if (x_desc_ != nullptr) {
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(x_desc_));
  }
}

void Net::AllocWorkspace() {
  const std::size_t n = static_cast<std::size_t>(max_batch_);
  d_u8_.Reset(n * static_cast<std::size_t>(kPix));
  d_x_.Reset(n * static_cast<std::size_t>(kPix));
  d_y_.Reset(n);
  d_c1_.Reset(n * 64 * 32 * 32);
  d_r1_.Reset(n * 64 * 32 * 32);
  d_p1_.Reset(n * 64 * 16 * 16);
  d_c2_.Reset(n * 192 * 16 * 16);
  d_r2_.Reset(n * 192 * 16 * 16);
  d_p2_.Reset(n * 192 * 8 * 8);
  d_c3_.Reset(n * 384 * 8 * 8);
  d_r3_.Reset(n * 384 * 8 * 8);
  d_c4_.Reset(n * 256 * 8 * 8);
  d_r4_.Reset(n * 256 * 8 * 8);
  d_c5_.Reset(n * 256 * 8 * 8);
  d_r5_.Reset(n * 256 * 8 * 8);
  d_p5_.Reset(n * 256 * 4 * 4);
  d_fc1_.Reset(n * kHidden1);
  d_ln_.Reset(n * kHidden1);
  d_ln_y_.Reset(n * kHidden1);
  d_fc2_.Reset(n * kHidden2);
  d_fc2_y_.Reset(n * kHidden2);
  d_logits_.Reset(n * kClasses);
  d_pred_.Reset(n);
  d_mean_.Reset(n);
  d_inv_.Reset(n);
  d_xhat_.Reset(n * kHidden1);
  d_losses_.Reset(n);
  d_dlogits_.Reset(n * kClasses);
  d_dx_.Reset(n * 64 * 32 * 32);
  d_dy_.Reset(n * 64 * 32 * 32);
}

void Net::FreeWorkspace() {
  d_dy_.Free();
  d_dx_.Free();
  d_dlogits_.Free();
  d_losses_.Free();
  d_xhat_.Free();
  d_inv_.Free();
  d_mean_.Free();
  d_pred_.Free();
  d_logits_.Free();
  d_fc2_y_.Free();
  d_fc2_.Free();
  d_ln_y_.Free();
  d_ln_.Free();
  d_fc1_.Free();
  d_p5_.Free();
  d_r5_.Free();
  d_c5_.Free();
  d_r4_.Free();
  d_c4_.Free();
  d_r3_.Free();
  d_c3_.Free();
  d_p2_.Free();
  d_r2_.Free();
  d_c2_.Free();
  d_p1_.Free();
  d_r1_.Free();
  d_c1_.Free();
  d_y_.Free();
  d_x_.Free();
  d_u8_.Free();
}

void Net::RecreateWorkspace() {
  FreeWorkspace();
  AllocWorkspace();
}

void Net::QueryWorkspace() {
  workspace_bytes_ = 0;
  BindBatch(max_batch_);
  for (int i = 0; i < 5; ++i) {
    std::size_t bytes = 0;
    const cudnnTensorDescriptor_t in_desc = ConvInDesc(i);
    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        cudnn_, in_desc, filter_[i], conv_[i], c_desc_[i],
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &bytes));
    if (bytes > workspace_bytes_) {
      workspace_bytes_ = bytes;
    }
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        cudnn_, filter_[i], c_desc_[i], conv_[i], in_desc,
        CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, &bytes));
    if (bytes > workspace_bytes_) {
      workspace_bytes_ = bytes;
    }
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
        cudnn_, in_desc, c_desc_[i], conv_[i], filter_[i],
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, &bytes));
    if (bytes > workspace_bytes_) {
      workspace_bytes_ = bytes;
    }
  }
  if (workspace_bytes_ < 1) {
    workspace_bytes_ = 1;
  }
  d_workspace_.Reset(workspace_bytes_);
}

void Net::BindBatch(int n) {
  if (n == bound_) {
    return;
  }
  SetTensor(x_desc_, n, 3, 32, 32);
  for (int i = 0; i < 5; ++i) {
    SetTensor(c_desc_[i], n, kConvOutC[i], kConvInH[i], kConvInH[i]);
  }
  for (int i = 0; i < 3; ++i) {
    const int out_h = kPoolInH[i] / 2;
    SetTensor(p_desc_[i], n, kPoolC[i], out_h, out_h);
  }
  SetTensor(fc_desc_[0], n, kHidden1, 1, 1);
  SetTensor(fc_desc_[1], n, kHidden2, 1, 1);
  SetTensor(fc_desc_[2], n, kClasses, 1, 1);
  bound_ = n;
}

void Net::SetNorm(const float mean[3], const float stdev[3]) {
  for (int c = 0; c < 3; ++c) {
    h_mean_[c] = mean[c];
    h_std_[c] = stdev[c];
  }
  CUDA_CHECK(cudaMemcpy(d_norm_mean_.data, h_mean_, 3 * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_norm_std_.data, h_std_, 3 * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Net::UploadBatch(const unsigned char* images, const int* labels, int n) {
  if (n < 1 || n > max_batch_) {
    Fail(2, "размер батча вне диапазона");
  }
  batch_ = n;
  BindBatch(n);
  CUDA_CHECK(cudaMemcpy(d_u8_.data, images, static_cast<std::size_t>(n) * kPix,
                        cudaMemcpyHostToDevice));
  LaunchPackNorm(d_u8_.data, d_x_.data, n, d_norm_mean_.data, d_norm_std_.data);
  if (labels != nullptr) {
    CUDA_CHECK(cudaMemcpy(d_y_.data, labels,
                          static_cast<std::size_t>(n) * sizeof(int),
                          cudaMemcpyHostToDevice));
  }
}

cudnnTensorDescriptor_t Net::ConvInDesc(int layer) const {
  if (layer == 0) {
    return x_desc_;
  }
  if (layer == 1) {
    return p_desc_[0];
  }
  if (layer == 2) {
    return p_desc_[1];
  }
  return c_desc_[layer - 1];
}

void Net::ConvReluForward(int layer, const float* x, float* conv, float* relu) {
  const float alpha = 1.f;
  const float beta = 0.f;
  const cudnnTensorDescriptor_t in_desc = ConvInDesc(layer);
  CUDNN_CHECK(cudnnConvolutionForward(
      cudnn_, &alpha, in_desc, x, filter_[layer],
      d_params_.data + ConvWOffset(layer), conv_[layer],
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, d_workspace_.data,
      workspace_bytes_, &beta, c_desc_[layer], conv));
  CUDNN_CHECK(cudnnAddTensor(cudnn_, &alpha, bias_[layer],
                             d_params_.data + ConvBOffset(layer), &alpha,
                             c_desc_[layer], conv));
  CUDNN_CHECK(cudnnActivationForward(cudnn_, act_, &alpha, c_desc_[layer], conv,
                                     &beta, c_desc_[layer], relu));
}

void Net::PoolForward(int pool, const float* x, float* y) {
  const float alpha = 1.f;
  const float beta = 0.f;
  const int conv = pool == 2 ? 4 : pool;
  CUDNN_CHECK(cudnnPoolingForward(cudnn_, pool_, &alpha, c_desc_[conv], x,
                                  &beta, p_desc_[pool], y));
}

void Net::LinearForward(const float* x, float* y, int in_off, int b_off,
                        int in_f, int out_f) {
  GemmRow(cublas_, x, d_params_.data + in_off, y, batch_, in_f, out_f);
  LaunchAddBias(y, d_params_.data + b_off, batch_, out_f);
}

void Net::Forward() {
  ConvReluForward(0, d_x_.data, d_c1_.data, d_r1_.data);
  PoolForward(0, d_r1_.data, d_p1_.data);
  ConvReluForward(1, d_p1_.data, d_c2_.data, d_r2_.data);
  PoolForward(1, d_r2_.data, d_p2_.data);
  ConvReluForward(2, d_p2_.data, d_c3_.data, d_r3_.data);
  ConvReluForward(3, d_r3_.data, d_c4_.data, d_r4_.data);
  ConvReluForward(4, d_r4_.data, d_c5_.data, d_r5_.data);
  PoolForward(2, d_r5_.data, d_p5_.data);
  LinearForward(d_p5_.data, d_fc1_.data, kOffF1W, kOffF1B, kFc1, kHidden1);
  LaunchLayerNorm(d_fc1_.data, d_params_.data + kOffGamma,
                  d_params_.data + kOffBeta, d_ln_.data, d_mean_.data,
                  d_inv_.data, d_xhat_.data, batch_, kHidden1, kLnEps);
  const float alpha = 1.f;
  const float beta = 0.f;
  CUDNN_CHECK(cudnnActivationForward(cudnn_, act_, &alpha, fc_desc_[0],
                                     d_ln_.data, &beta, fc_desc_[0],
                                     d_ln_y_.data));
  LinearForward(d_ln_y_.data, d_fc2_.data, kOffF2W, kOffF2B, kHidden1,
                kHidden2);
  CUDNN_CHECK(cudnnActivationForward(cudnn_, act_, &alpha, fc_desc_[1],
                                     d_fc2_.data, &beta, fc_desc_[1],
                                     d_fc2_y_.data));
  LinearForward(d_fc2_y_.data, d_logits_.data, kOffF3W, kOffF3B, kHidden2,
                kClasses);
  LaunchArgMax(d_logits_.data, d_pred_.data, batch_, kClasses);
}

void Net::Loss() {
  const float inv_n = 1.f / static_cast<float>(batch_);
  LaunchSoftmaxCe(d_logits_.data, d_y_.data, d_losses_.data, d_dlogits_.data,
                  batch_, kClasses, inv_n);
  LaunchReduceSum(d_losses_.data, d_partial_.data, d_loss_.data, batch_, inv_n);
}

void Net::LossAccum() {
  LaunchSoftmaxCe(d_logits_.data, d_y_.data, d_losses_.data, d_dlogits_.data,
                  batch_, kClasses, 1.f / static_cast<float>(batch_));
  LaunchReduceSum(d_losses_.data, d_partial_.data, d_loss_.data, batch_, 1.f);
  LaunchAddScalar(d_epoch_.data, d_loss_.data);
}

void Net::ZeroEpochLoss() {
  CUDA_CHECK(cudaMemset(d_epoch_.data, 0, sizeof(float)));
}

void Net::PoolBackward(int pool, const float* y, const float* dy,
                       const float* x, float* dx) {
  const float alpha = 1.f;
  const float beta = 0.f;
  const int conv = pool == 2 ? 4 : pool;
  CUDNN_CHECK(cudnnPoolingBackward(cudnn_, pool_, &alpha, p_desc_[pool], y,
                                   p_desc_[pool], dy, c_desc_[conv], x, &beta,
                                   c_desc_[conv], dx));
}

void Net::ConvBackward(int layer, const float* x, const float* dy, float* dx) {
  const float alpha = 1.f;
  const float beta = 0.f;
  const cudnnTensorDescriptor_t in_desc = ConvInDesc(layer);
  CUDNN_CHECK(cudnnConvolutionBackwardFilter(
      cudnn_, &alpha, in_desc, x, c_desc_[layer], dy, conv_[layer],
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, d_workspace_.data, workspace_bytes_,
      &beta, filter_[layer], d_grads_.data + ConvWOffset(layer)));
  CUDNN_CHECK(cudnnConvolutionBackwardBias(cudnn_, &alpha, c_desc_[layer], dy,
                                           &beta, bias_[layer],
                                           d_grads_.data + ConvBOffset(layer)));
  if (dx == nullptr) {
    return;
  }
  CUDNN_CHECK(cudnnConvolutionBackwardData(
      cudnn_, &alpha, filter_[layer], d_params_.data + ConvWOffset(layer),
      c_desc_[layer], dy, conv_[layer], CUDNN_CONVOLUTION_BWD_DATA_ALGO_1,
      d_workspace_.data, workspace_bytes_, &beta, in_desc, dx));
}

void Net::LinearBackward(const float* x, const float* dy, float* dx, int in_off,
                         int b_off, int in_f, int out_f) {
  GemmAtB(cublas_, x, dy, d_grads_.data + in_off, in_f, batch_, out_f);
  LaunchSumRows(dy, d_grads_.data + b_off, batch_, out_f);
  if (dx != nullptr) {
    GemmABt(cublas_, dy, d_params_.data + in_off, dx, batch_, out_f, in_f);
  }
}

void Net::ReluBackward(cudnnTensorDescriptor_t desc, const float* y,
                       const float* dy, const float* x, float* dx) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CUDNN_CHECK(cudnnActivationBackward(cudnn_, act_, &alpha, desc, y, desc, dy,
                                      desc, x, &beta, desc, dx));
}

void Net::Backward() {
  CUDA_CHECK(cudaMemset(d_grads_.data, 0,
                        static_cast<std::size_t>(kParams) * sizeof(float)));
  LinearBackward(d_fc2_y_.data, d_dlogits_.data, d_dy_.data, kOffF3W, kOffF3B,
                 kHidden2, kClasses);
  ReluBackward(fc_desc_[1], d_fc2_y_.data, d_dy_.data, d_fc2_.data, d_dx_.data);
  LinearBackward(d_ln_y_.data, d_dx_.data, d_dy_.data, kOffF2W, kOffF2B,
                 kHidden1, kHidden2);
  ReluBackward(fc_desc_[0], d_ln_y_.data, d_dy_.data, d_ln_.data, d_dx_.data);
  LaunchLayerNormBackward(d_dx_.data, d_xhat_.data, d_inv_.data,
                          d_params_.data + kOffGamma, d_dy_.data, batch_,
                          kHidden1);
  LaunchLayerNormParamGrad(d_dx_.data, d_xhat_.data, d_grads_.data + kOffGamma,
                           d_grads_.data + kOffBeta, batch_, kHidden1);
  LinearBackward(d_p5_.data, d_dy_.data, d_dx_.data, kOffF1W, kOffF1B, kFc1,
                 kHidden1);
  PoolBackward(2, d_p5_.data, d_dx_.data, d_r5_.data, d_dy_.data);
  ReluBackward(c_desc_[4], d_r5_.data, d_dy_.data, d_c5_.data, d_dx_.data);
  ConvBackward(4, d_r4_.data, d_dx_.data, d_dy_.data);
  ReluBackward(c_desc_[3], d_r4_.data, d_dy_.data, d_c4_.data, d_dx_.data);
  ConvBackward(3, d_r3_.data, d_dx_.data, d_dy_.data);
  ReluBackward(c_desc_[2], d_r3_.data, d_dy_.data, d_c3_.data, d_dx_.data);
  ConvBackward(2, d_p2_.data, d_dx_.data, d_dy_.data);
  PoolBackward(1, d_p2_.data, d_dy_.data, d_r2_.data, d_dx_.data);
  ReluBackward(c_desc_[1], d_r2_.data, d_dx_.data, d_c2_.data, d_dy_.data);
  ConvBackward(1, d_p1_.data, d_dy_.data, d_dx_.data);
  PoolBackward(0, d_p1_.data, d_dx_.data, d_r1_.data, d_dy_.data);
  ReluBackward(c_desc_[0], d_r1_.data, d_dy_.data, d_c1_.data, d_dx_.data);
  ConvBackward(0, d_x_.data, d_dx_.data, nullptr);
}

void Net::Sgd(float lr) {
  LaunchSgd(d_params_.data, d_grads_.data, kParams, lr);
}

void Net::CopyWeightsFrom(const std::vector<float>& weights) {
  if (static_cast<int>(weights.size()) != kParams) {
    Fail(1, "внутренняя ошибка: число весов");
  }
  CUDA_CHECK(cudaMemcpy(d_params_.data, weights.data(),
                        static_cast<std::size_t>(kParams) * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Net::CopyWeightsTo(std::vector<float>& weights) const {
  weights.resize(static_cast<std::size_t>(kParams));
  CUDA_CHECK(cudaMemcpy(weights.data(), d_params_.data,
                        static_cast<std::size_t>(kParams) * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

void Net::CopyGradsTo(std::vector<float>& grads) const {
  grads.resize(static_cast<std::size_t>(kParams));
  CUDA_CHECK(cudaMemcpy(grads.data(), d_grads_.data,
                        static_cast<std::size_t>(kParams) * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

void Net::DownloadLogits(float* host) const {
  CUDA_CHECK(
      cudaMemcpy(host, d_logits_.data,
                 static_cast<std::size_t>(batch_ * kClasses) * sizeof(float),
                 cudaMemcpyDeviceToHost));
}

void Net::DownloadPred(int* host) const {
  CUDA_CHECK(cudaMemcpy(host, d_pred_.data,
                        static_cast<std::size_t>(batch_) * sizeof(int),
                        cudaMemcpyDeviceToHost));
}

void Net::DownloadInput(float* host) const {
  CUDA_CHECK(cudaMemcpy(host, d_x_.data,
                        static_cast<std::size_t>(batch_ * kPix) * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

void Net::DownloadFc1(float* host) const {
  CUDA_CHECK(
      cudaMemcpy(host, d_fc1_.data,
                 static_cast<std::size_t>(batch_ * kHidden1) * sizeof(float),
                 cudaMemcpyDeviceToHost));
}

void Net::DownloadLn(float* host) const {
  CUDA_CHECK(
      cudaMemcpy(host, d_ln_.data,
                 static_cast<std::size_t>(batch_ * kHidden1) * sizeof(float),
                 cudaMemcpyDeviceToHost));
}

float Net::ReadLoss() const { return ReadDevice(d_loss_.data); }

float Net::ReadEpochLoss() const { return ReadDevice(d_epoch_.data); }

void InitWeights(std::vector<float>& weights, unsigned seed) {
  weights.assign(static_cast<std::size_t>(Net::kParams), 0.f);
  std::mt19937 rng(seed);
  for (int i = 0; i < 5; ++i) {
    const int fan = kConvInC[i] * kConvK[i] * kConvK[i];
    const float std = std::sqrt(2.f / static_cast<float>(fan));
    const int wcount = kConvOutC[i] * fan;
    FillNormal(weights, ConvWOffset(i), wcount, std, rng);
  }
  FillNormal(weights, kOffF1W, Net::kF1W, std::sqrt(2.f / 4096.f), rng);
  FillNormal(weights, kOffF2W, Net::kF2W, std::sqrt(2.f / 512.f), rng);
  FillNormal(weights, kOffF3W, Net::kF3W, std::sqrt(2.f / 256.f), rng);
  for (int i = 0; i < Net::kGamma; ++i) {
    weights[static_cast<std::size_t>(kOffGamma + i)] = 1.f;
  }
}
