#pragma once

#include <vector>

#include "cuda_check.h"
#include "device_buffer.h"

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
  void UploadDataset(const float* x, const float* y, int n);
  void UploadIndex(const int* index, int n);
  void GatherBatch(int start, int count);
  void Forward();
  void Loss();
  void LossAccum();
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
  int data_n_ = 0;
  bool input_scaled_ = false;

  cublasHandle_t cublas_ = nullptr;
  cudnnHandle_t cudnn_ = nullptr;
  cudnnActivationDescriptor_t act_ = nullptr;
  cudnnTensorDescriptor_t hidden_ = nullptr;

  DeviceBuffer<float> d_x_raw_;
  DeviceBuffer<float> d_x_;
  DeviceBuffer<float> d_y_;
  DeviceBuffer<float> d_z_;
  DeviceBuffer<float> d_h_;
  DeviceBuffer<float> d_p_;
  DeviceBuffer<float> d_sq_;
  DeviceBuffer<float> d_dp_;
  DeviceBuffer<float> d_dh_;
  DeviceBuffer<float> d_dz_;
  DeviceBuffer<float> d_params_;
  DeviceBuffer<float> d_grads_;
  DeviceBuffer<float> d_loss_;
  DeviceBuffer<float> d_partial_;
  DeviceBuffer<float> d_epoch_sum_;
  DeviceBuffer<float> d_data_x_;
  DeviceBuffer<float> d_data_y_;
  DeviceBuffer<int> d_index_;
};

void InitWeights(std::vector<float>& weights, unsigned seed);
