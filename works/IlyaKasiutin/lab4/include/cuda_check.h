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

inline void CheckCuda(cudaError_t status, const char* call, const char* file,
                      int line) {
  if (status == cudaSuccess) {
    return;
  }
  std::cerr << file << ':' << line << " CUDA " << call << ": "
            << cudaGetErrorString(status) << '\n';
  std::exit(1);
}

inline void CheckCublas(cublasStatus_t status, const char* call,
                        const char* file, int line) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return;
  }
  std::cerr << file << ':' << line << " cuBLAS " << call << ": "
            << cublasGetStatusString(status) << '\n';
  std::exit(1);
}

inline void CheckCudnn(cudnnStatus_t status, const char* call, const char* file,
                       int line) {
  if (status == CUDNN_STATUS_SUCCESS) {
    return;
  }
  std::cerr << file << ':' << line << " cuDNN " << call << ": "
            << cudnnGetErrorString(status) << '\n';
  std::exit(1);
}

#define CUDA_CHECK(call) CheckCuda((call), #call, __FILE__, __LINE__)
#define CUBLAS_CHECK(call) CheckCublas((call), #call, __FILE__, __LINE__)
#define CUDNN_CHECK(call) CheckCudnn((call), #call, __FILE__, __LINE__)
