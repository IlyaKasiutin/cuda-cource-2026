#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdlib>
#include <iostream>
#include <string>

inline void Fail(int code, const std::string& message) {
  std::cerr << message << '\n';
  std::exit(code);
}

inline void CheckCuda(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::cerr << "ошибка CUDA: " << cudaGetErrorString(status) << '\n';
  std::exit(1);
}

inline void CheckCublas(cublasStatus_t status) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return;
  }
  std::cerr << "ошибка cuBLAS: " << cublasGetStatusString(status) << '\n';
  std::exit(1);
}

inline void CheckCudnn(cudnnStatus_t status) {
  if (status == CUDNN_STATUS_SUCCESS) {
    return;
  }
  std::cerr << "ошибка cuDNN: " << cudnnGetErrorString(status) << '\n';
  std::exit(1);
}
