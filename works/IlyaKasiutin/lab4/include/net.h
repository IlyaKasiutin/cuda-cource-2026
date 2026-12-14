#pragma once

#include <vector>

#include "cuda_check.h"

class Net {
 public:
  static constexpr int kHidden = 16;
  static constexpr int kParams = kHidden * 3 + 1;

  explicit Net(int max_batch);
  ~Net();

  Net(const Net&) = delete;
  Net& operator=(const Net&) = delete;

  void RecreateWorkspace();
  void Upload(const float* x, const float* y, int n);
  void Forward();
  void Loss();
  void BackwardGrads();
  void Sgd(float lr);
  void ZeroEpochSum();
  void AccumulateSquares();

  void CopyWeightsFrom(const std::vector<float>& weights);
  void CopyWeightsTo(std::vector<float>& weights) const;
  void CopyGradsTo(std::vector<float>& grads) const;
  void DownloadPred(float* host) const;

  float ReadLossSum() const;
  float ReadEpochSum() const;
  int batch() const { return batch_; }

 private:
  void AllocWorkspace();
  void FreeWorkspace();
  void BindBatch(int n);

  int max_batch_ = 0;
  int batch_ = 0;
  int bound_ = -1;

  cublasHandle_t cublas_ = nullptr;
  cudnnHandle_t cudnn_ = nullptr;
  cudnnActivationDescriptor_t act_ = nullptr;
  cudnnTensorDescriptor_t hidden_ = nullptr;

  float* d_x_raw_ = nullptr;
  float* d_x_ = nullptr;
  float* d_y_ = nullptr;
  float* d_z_ = nullptr;
  float* d_h_ = nullptr;
  float* d_p_ = nullptr;
  float* d_sq_ = nullptr;
  float* d_dp_ = nullptr;
  float* d_dh_ = nullptr;
  float* d_dz_ = nullptr;
  float* d_params_ = nullptr;
  float* d_grads_ = nullptr;
  float* d_loss_ = nullptr;
  float* d_partial_ = nullptr;
  float* d_epoch_sum_ = nullptr;
};

void InitWeights(std::vector<float>& weights, unsigned seed);
