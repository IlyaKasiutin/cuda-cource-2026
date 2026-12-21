#pragma once

#include <cstddef>
#include <vector>

#include "cuda_check.h"
#include "device_buffer.h"

class Net {
 public:
  static constexpr int kImg = 32;
  static constexpr int kChan = 3;
  static constexpr int kPix = kChan * kImg * kImg;
  static constexpr int kClasses = 100;
  static constexpr int kFc1 = 4096;
  static constexpr int kHidden1 = 512;
  static constexpr int kHidden2 = 256;
  static constexpr float kLnEps = 1e-5f;

  static constexpr int kC1W = 64 * 3 * 3 * 3;
  static constexpr int kC1B = 64;
  static constexpr int kC2W = 192 * 64 * 5 * 5;
  static constexpr int kC2B = 192;
  static constexpr int kC3W = 384 * 192 * 3 * 3;
  static constexpr int kC3B = 384;
  static constexpr int kC4W = 256 * 384 * 3 * 3;
  static constexpr int kC4B = 256;
  static constexpr int kC5W = 256 * 256 * 3 * 3;
  static constexpr int kC5B = 256;
  static constexpr int kF1W = 512 * 4096;
  static constexpr int kF1B = 512;
  static constexpr int kGamma = 512;
  static constexpr int kBeta = 512;
  static constexpr int kF2W = 256 * 512;
  static constexpr int kF2B = 256;
  static constexpr int kF3W = 100 * 256;
  static constexpr int kF3B = 100;
  static constexpr int kParams = kC1W + kC1B + kC2W + kC2B + kC3W + kC3B +
                                 kC4W + kC4B + kC5W + kC5B + kF1W + kF1B +
                                 kGamma + kBeta + kF2W + kF2B + kF3W + kF3B;

  explicit Net(int max_batch);
  ~Net();

  Net(const Net&) = delete;
  Net& operator=(const Net&) = delete;

  void RecreateWorkspace();
  void UploadBatch(const unsigned char* images, const int* labels, int n);
  void SetNorm(const float mean[3], const float stdev[3]);
  void Forward();
  void Loss();
  void LossAccum();
  void ZeroEpochLoss();
  void Backward();
  void Sgd(float lr);

  void CopyWeightsFrom(const std::vector<float>& weights);
  void CopyWeightsTo(std::vector<float>& weights) const;
  void CopyGradsTo(std::vector<float>& grads) const;
  void DownloadLogits(float* host) const;
  void DownloadPred(int* host) const;
  void DownloadInput(float* host) const;
  void DownloadFc1(float* host) const;
  void DownloadLn(float* host) const;

  float ReadLoss() const;
  float ReadEpochLoss() const;
  int batch() const { return batch_; }
  int max_batch() const { return max_batch_; }

 private:
  void AllocWorkspace();
  void FreeWorkspace();
  void CreateDescriptors();
  void DestroyDescriptors();
  void BindBatch(int n);
  void QueryWorkspace();
  void ConvReluForward(int layer, const float* x, float* conv, float* relu);
  void PoolForward(int pool, const float* x, float* y);
  void LinearForward(const float* x, float* y, int in_off, int b_off, int in_f,
                     int out_f);
  void ConvBackward(int layer, const float* x, const float* dy, float* dx);
  void PoolBackward(int pool, const float* y, const float* dy, const float* x,
                    float* dx);
  void LinearBackward(const float* x, const float* dy, float* dx, int in_off,
                      int b_off, int in_f, int out_f);
  void ReluBackward(cudnnTensorDescriptor_t desc, const float* y,
                    const float* dy, const float* x, float* dx);
  cudnnTensorDescriptor_t ConvInDesc(int layer) const;

  int max_batch_ = 0;
  int batch_ = 0;
  int bound_ = -1;
  std::size_t workspace_bytes_ = 0;

  float h_mean_[3] = {0.f, 0.f, 0.f};
  float h_std_[3] = {1.f, 1.f, 1.f};

  cublasHandle_t cublas_ = nullptr;
  cudnnHandle_t cudnn_ = nullptr;
  cudnnActivationDescriptor_t act_ = nullptr;
  cudnnPoolingDescriptor_t pool_ = nullptr;
  cudnnConvolutionDescriptor_t conv_[5] = {};
  cudnnFilterDescriptor_t filter_[5] = {};
  cudnnTensorDescriptor_t bias_[5] = {};
  cudnnTensorDescriptor_t x_desc_ = nullptr;
  cudnnTensorDescriptor_t c_desc_[5] = {};
  cudnnTensorDescriptor_t p_desc_[3] = {};
  cudnnTensorDescriptor_t fc_desc_[3] = {};

  DeviceBuffer<unsigned char> d_u8_;
  DeviceBuffer<float> d_x_;
  DeviceBuffer<int> d_y_;
  DeviceBuffer<float> d_c1_;
  DeviceBuffer<float> d_r1_;
  DeviceBuffer<float> d_p1_;
  DeviceBuffer<float> d_c2_;
  DeviceBuffer<float> d_r2_;
  DeviceBuffer<float> d_p2_;
  DeviceBuffer<float> d_c3_;
  DeviceBuffer<float> d_r3_;
  DeviceBuffer<float> d_c4_;
  DeviceBuffer<float> d_r4_;
  DeviceBuffer<float> d_c5_;
  DeviceBuffer<float> d_r5_;
  DeviceBuffer<float> d_p5_;
  DeviceBuffer<float> d_fc1_;
  DeviceBuffer<float> d_ln_;
  DeviceBuffer<float> d_ln_y_;
  DeviceBuffer<float> d_fc2_;
  DeviceBuffer<float> d_fc2_y_;
  DeviceBuffer<float> d_logits_;
  DeviceBuffer<int> d_pred_;
  DeviceBuffer<float> d_mean_;
  DeviceBuffer<float> d_inv_;
  DeviceBuffer<float> d_xhat_;
  DeviceBuffer<float> d_losses_;
  DeviceBuffer<float> d_dlogits_;
  DeviceBuffer<float> d_dx_;
  DeviceBuffer<float> d_dy_;
  DeviceBuffer<float> d_params_;
  DeviceBuffer<float> d_grads_;
  DeviceBuffer<float> d_loss_;
  DeviceBuffer<float> d_partial_;
  DeviceBuffer<float> d_epoch_;
  DeviceBuffer<float> d_norm_mean_;
  DeviceBuffer<float> d_norm_std_;
  DeviceBuffer<unsigned char> d_workspace_;
};

void InitWeights(std::vector<float>& weights, unsigned seed);

int ParamOffsetC1W();
int ParamOffsetGamma();
int ParamOffsetF3W();
