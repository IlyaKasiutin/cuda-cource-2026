cmake_minimum_required(VERSION 3.20)
project(lab4 LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)

set(CUDNN_HINTS "${CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}")
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDNN_HINTS} ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDNN_HINTS} "${CUDAToolkit_LIBRARY_DIR}"
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found. Set -DCUDNN_ROOT to its installation directory.")
endif()

add_executable(submission src/main.cu src/kernels.cu src/net.cu src/io.cu src/run.cu)
target_include_directories(submission PRIVATE include "${CUDNN_INCLUDE_DIR}")
target_link_libraries(submission PRIVATE CUDA::cublas "${CUDNN_LIBRARY}")
target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
             CUDA_ARCHITECTURES 75)
