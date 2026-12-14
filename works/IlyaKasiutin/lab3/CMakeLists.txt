cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

set(LODEPNG_DIR ${CMAKE_CURRENT_BINARY_DIR}/lodepng)
file(MAKE_DIRECTORY ${LODEPNG_DIR})
configure_file(vendor/lodepng.header ${LODEPNG_DIR}/lodepng.h COPYONLY)
configure_file(vendor/lodepng.source ${LODEPNG_DIR}/lodepng.cpp COPYONLY)

add_executable(submission src/main.cu src/kernels.cu src/image.cpp ${LODEPNG_DIR}/lodepng.cpp)
target_include_directories(submission PRIVATE include ${LODEPNG_DIR})
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(submission PRIVATE CUDA::cudart)
