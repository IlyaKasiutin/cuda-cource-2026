#pragma once

#include <cstddef>

#include "cuda_check.h"

template <class T>
class DeviceBuffer {
 public:
  T* data = nullptr;

  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count) { Reset(count); }

  ~DeviceBuffer() { Free(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data(other.data), count_(other.count_) {
    other.data = nullptr;
    other.count_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Free();
      data = other.data;
      count_ = other.count_;
      other.data = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  void Reset(std::size_t count) {
    Free();
    count_ = count;
    CUDA_CHECK(cudaMalloc(&data, count_ * sizeof(T)));
  }

  void Free() {
    if (data != nullptr) {
      CUDA_CHECK(cudaFree(data));
      data = nullptr;
    }
    count_ = 0;
  }

  std::size_t size() const { return count_; }

 private:
  std::size_t count_ = 0;
};
