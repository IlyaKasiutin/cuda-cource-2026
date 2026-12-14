#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "kernels.h"

namespace {

__device__ std::size_t RowIndex(int row, int col, int width) {
  return static_cast<std::size_t>(row) * width + col;
}

__device__ std::uint8_t SobelWindow(int top_left, int top, int top_right,
                                    int left, int right, int bottom_left,
                                    int bottom, int bottom_right) {
  const int gx =
      -top_left + top_right - 2 * left + 2 * right - bottom_left + bottom_right;
  const int gy =
      -top_left - 2 * top - top_right + bottom_left + 2 * bottom + bottom_right;
  const float grad_square = static_cast<float>(gx * gx + gy * gy);
  const int rounded = static_cast<int>(floorf(sqrtf(grad_square) + 0.5f));
  return static_cast<std::uint8_t>(rounded > 255 ? 255 : rounded);
}

__device__ std::uint8_t PixelOrZero(const std::uint8_t* gray, int width,
                                    int height, int x, int y) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return gray[RowIndex(y, x, width)];
}

template <int TileWidth>
__device__ __forceinline__ void StorePixel(const std::uint8_t tile[][TileWidth],
                                           std::uint8_t* output, int width,
                                           int height, int x, int y,
                                           int local_x, int local_y) {
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    output[index] = 0;
    return;
  }
  output[index] =
      SobelWindow(tile[local_y - 1][local_x - 1], tile[local_y - 1][local_x],
                  tile[local_y - 1][local_x + 1], tile[local_y][local_x - 1],
                  tile[local_y][local_x + 1], tile[local_y + 1][local_x - 1],
                  tile[local_y + 1][local_x], tile[local_y + 1][local_x + 1]);
}

__global__ void Grayscale(const std::uint8_t* rgb, std::uint8_t* gray,
                          int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  const std::uint8_t* pixel = rgb + index * 3;
  const int gray_value =
      (299 * pixel[0] + 587 * pixel[1] + 114 * pixel[2] + 500) / 1000;
  gray[index] = static_cast<std::uint8_t>(gray_value);
}

__global__ void SobelGlobal(const std::uint8_t* gray, std::uint8_t* output,
                            int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    output[index] = 0;
    return;
  }
  const std::uint8_t* center = gray + index;
  output[index] = SobelWindow(
      center[-width - 1], center[-width], center[-width + 1], center[-1],
      center[1], center[width - 1], center[width], center[width + 1]);
}

template <int BlockWidth, int BlockHeight>
__global__ void SobelShared(const std::uint8_t* gray, std::uint8_t* output,
                            int width, int height) {
  constexpr int tile_width = BlockWidth + 2;
  constexpr int tile_height = BlockHeight + 2;
  __shared__ std::uint8_t tile[tile_height][tile_width];

  const int origin_x = blockIdx.x * BlockWidth;
  const int origin_y = blockIdx.y * BlockHeight;
  const int thread_index = threadIdx.y * BlockWidth + threadIdx.x;
  for (int cell = thread_index; cell < tile_width * tile_height;
       cell += BlockWidth * BlockHeight) {
    const int local_y = cell / tile_width;
    const int local_x = cell - local_y * tile_width;
    tile[local_y][local_x] = PixelOrZero(
        gray, width, height, origin_x + local_x - 1, origin_y + local_y - 1);
  }
  __syncthreads();

  StorePixel<tile_width>(tile, output, width, height, origin_x + threadIdx.x,
                         origin_y + threadIdx.y, threadIdx.x + 1,
                         threadIdx.y + 1);
}

template <int BlockWidth, int BlockHeight>
void LaunchShared(const std::uint8_t* gray, std::uint8_t* output, int width,
                  int height) {
  const dim3 block(BlockWidth, BlockHeight);
  const dim3 grid((width + BlockWidth - 1) / BlockWidth,
                  (height + BlockHeight - 1) / BlockHeight);
  SobelShared<BlockWidth, BlockHeight>
      <<<grid, block>>>(gray, output, width, height);
}

struct SobelRow {
  int difference;
  int weighted_sum;
};

__device__ SobelRow ReadSobelRow(const std::uint8_t* center) {
  const int left = center[-1];
  const int middle = center[0];
  const int right = center[1];
  return {right - left, left + 2 * middle + right};
}

template <int Rows>
__device__ void WriteSobelColumn(const std::uint8_t* input, int input_stride,
                                 std::uint8_t* output, int width, int height,
                                 int first_y) {
  const int limit = height - 1 - first_y;
  const int end = limit < Rows ? limit : Rows;
  const int begin = first_y == 0 ? 1 : 0;
  if (first_y == 0) {
    output[0] = 0;
  }
  if (first_y + Rows >= height) {
    output[(height - 1 - first_y) * width] = 0;
  }
  if (begin >= end) {
    return;
  }

  input += begin * input_stride;
  SobelRow top = ReadSobelRow(input - input_stride);
  SobelRow middle = ReadSobelRow(input);
  for (int row = begin; row < end; ++row) {
    const SobelRow bottom = ReadSobelRow(input + input_stride);
    const int gx = top.difference + 2 * middle.difference + bottom.difference;
    const int gy = bottom.weighted_sum - top.weighted_sum;
    const float grad_square = static_cast<float>(gx * gx + gy * gy);
    const int rounded = static_cast<int>(floorf(sqrtf(grad_square) + 0.5f));
    output[row * width] =
        static_cast<std::uint8_t>(rounded > 255 ? 255 : rounded);
    top = middle;
    middle = bottom;
    input += input_stride;
  }
}

template <int BlockWidth, int BlockHeight, int PixelsPerThread>
__device__ void LoadCenterHalo(std::uint8_t* tile, int tile_width,
                               int tile_height, const std::uint8_t* gray,
                               int width, int height, int origin_x,
                               int origin_y) {
  constexpr int interior = BlockWidth * PixelsPerThread;
  for (int local_y = threadIdx.y; local_y < tile_height;
       local_y += BlockHeight) {
    const int image_y = origin_y + local_y - 1;
    const int image_x = origin_x + threadIdx.x * PixelsPerThread;
    std::uint8_t* dst =
        tile + local_y * tile_width + 1 + threadIdx.x * PixelsPerThread;
    if constexpr (PixelsPerThread == 1) {
      dst[0] = PixelOrZero(gray, width, height, image_x, image_y);
    } else if (image_y < 0 || image_y >= height) {
      dst[0] = 0;
      dst[1] = 0;
      dst[2] = 0;
      dst[3] = 0;
    } else if ((width & 3) == 0 && image_x + PixelsPerThread <= width) {
      const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(
          gray + RowIndex(image_y, image_x, width));
      dst[0] = static_cast<std::uint8_t>(word);
      dst[1] = static_cast<std::uint8_t>(word >> 8);
      dst[2] = static_cast<std::uint8_t>(word >> 16);
      dst[3] = static_cast<std::uint8_t>(word >> 24);
    } else {
      dst[0] = PixelOrZero(gray, width, height, image_x, image_y);
      dst[1] = PixelOrZero(gray, width, height, image_x + 1, image_y);
      dst[2] = PixelOrZero(gray, width, height, image_x + 2, image_y);
      dst[3] = PixelOrZero(gray, width, height, image_x + 3, image_y);
    }
  }

  const int thread = threadIdx.y * BlockWidth + threadIdx.x;
  constexpr int threads = BlockWidth * BlockHeight;
  for (int side = thread; side < 2 * tile_height; side += threads) {
    const bool left = side < tile_height;
    const int local_y = side % tile_height;
    const int local_x = left ? 0 : tile_width - 1;
    const int image_x = left ? origin_x - 1 : origin_x + interior;
    tile[local_y * tile_width + local_x] =
        PixelOrZero(gray, width, height, image_x, origin_y + local_y - 1);
  }
}

template <int BlockWidth, int BlockHeight>
__global__ void SobelSlide(const std::uint8_t* gray, std::uint8_t* output,
                           int width, int height) {
  constexpr int rows = BlockHeight;
  constexpr int output_height = BlockHeight * rows;
  constexpr int tile_width = BlockWidth + 2;
  constexpr int tile_height = output_height + 2;
  __shared__ std::uint8_t tile[tile_height * tile_width];

  const int origin_x = blockIdx.x * BlockWidth;
  const int origin_y = blockIdx.y * output_height;
  const int thread = threadIdx.y * BlockWidth + threadIdx.x;
  constexpr int threads = BlockWidth * BlockHeight;
  for (int cell = thread; cell < tile_width * tile_height; cell += threads) {
    const int local_y = cell / tile_width;
    const int local_x = cell - local_y * tile_width;
    tile[cell] = PixelOrZero(gray, width, height, origin_x + local_x - 1,
                             origin_y + local_y - 1);
  }
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int y = origin_y + threadIdx.y * rows;
  if (x >= width || y >= height) {
    return;
  }
  std::uint8_t* column = output + RowIndex(y, x, width);
  if (x == 0 || x + 1 == width) {
    for (int row = 0; row < rows && y + row < height; ++row) {
      column[row * width] = 0;
    }
    return;
  }
  const int center = (threadIdx.y * rows + 1) * tile_width + threadIdx.x + 1;
  WriteSobelColumn<rows>(tile + center, tile_width, column, width, height, y);
}

template <int BlockWidth, int BlockHeight>
void LaunchSlide(const std::uint8_t* gray, std::uint8_t* output, int width,
                 int height) {
  constexpr int output_height = BlockHeight * BlockHeight;
  const dim3 block(BlockWidth, BlockHeight);
  const dim3 grid((width + BlockWidth - 1) / BlockWidth,
                  (height + output_height - 1) / output_height);
  SobelSlide<BlockWidth, BlockHeight>
      <<<grid, block>>>(gray, output, width, height);
}

__device__ void ReadSobelQuad(const std::uint8_t* first, SobelRow out[4]) {
  const int left = first[-1];
  const int p0 = first[0];
  const int p1 = first[1];
  const int p2 = first[2];
  const int p3 = first[3];
  const int right = first[4];
  out[0] = {p1 - left, left + 2 * p0 + p1};
  out[1] = {p2 - p0, p0 + 2 * p1 + p2};
  out[2] = {p3 - p1, p1 + 2 * p2 + p3};
  out[3] = {right - p2, p2 + 2 * p3 + right};
}

__device__ std::uint8_t ColumnMagnitude(const SobelRow& top,
                                        const SobelRow& middle,
                                        const SobelRow& bottom) {
  const int gx = top.difference + 2 * middle.difference + bottom.difference;
  const int gy = bottom.weighted_sum - top.weighted_sum;
  const float grad_square = static_cast<float>(gx * gx + gy * gy);
  const int rounded = static_cast<int>(floorf(sqrtf(grad_square) + 0.5f));
  return static_cast<std::uint8_t>(rounded > 255 ? 255 : rounded);
}

struct QuadOrigin {
  int width;
  int height;
  int x;
  int first_y;
};

__device__ void ZeroQuadSpan(std::uint8_t* output, int width, int offset,
                             int span) {
  for (int row = 0; row < span; ++row) {
    output[row * width + offset] = 0;
  }
}

template <int Rows>
__device__ void WriteQuadBorders(std::uint8_t* output, QuadOrigin origin,
                                 bool interior[4]) {
  const int span = origin.first_y + Rows < origin.height
                       ? Rows
                       : origin.height - origin.first_y;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int column = origin.x + i;
    interior[i] = column > 0 && column + 1 < origin.width;
    if (column >= origin.width) {
      continue;
    }
    if (!interior[i]) {
      ZeroQuadSpan(output, origin.width, i, span);
      continue;
    }
    if (origin.first_y == 0) {
      output[i] = 0;
    }
    if (origin.first_y + Rows >= origin.height) {
      output[(origin.height - 1 - origin.first_y) * origin.width + i] = 0;
    }
  }
}

__device__ bool AnyInterior(const bool interior[4]) {
  bool any = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    any = any || interior[i];
  }
  return any;
}

__device__ void PackMagnitudeRow(const SobelRow top[4],
                                 const SobelRow middle[4],
                                 const SobelRow bottom[4],
                                 std::uint8_t* output) {
  std::uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint8_t value = ColumnMagnitude(top[i], middle[i], bottom[i]);
    packed |= static_cast<std::uint32_t>(value) << (8 * i);
  }
  *reinterpret_cast<std::uint32_t*>(output) = packed;
}

__device__ void StoreMagnitudeRow(const SobelRow top[4],
                                  const SobelRow middle[4],
                                  const SobelRow bottom[4],
                                  const bool interior[4],
                                  std::uint8_t* output) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (interior[i]) {
      output[i] = ColumnMagnitude(top[i], middle[i], bottom[i]);
    }
  }
}

__device__ void ShiftQuadRows(SobelRow top[4], SobelRow middle[4],
                              const SobelRow bottom[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    top[i] = middle[i];
    middle[i] = bottom[i];
  }
}

template <int Rows>
__device__ void WriteSobelQuad(const std::uint8_t* first_center,
                               int input_stride, std::uint8_t* output,
                               QuadOrigin origin) {
  bool interior[4];
  WriteQuadBorders<Rows>(output, origin, interior);
  const int limit = origin.height - 1 - origin.first_y;
  const int end = limit < Rows ? limit : Rows;
  const int begin = origin.first_y == 0 ? 1 : 0;
  if (begin >= end || !AnyInterior(interior)) {
    return;
  }

  const std::uint8_t* input = first_center + begin * input_stride;
  SobelRow top[4];
  SobelRow middle[4];
  ReadSobelQuad(input - input_stride, top);
  ReadSobelQuad(input, middle);
  const bool vector_row =
      (origin.width & 3) == 0 && origin.x > 0 && origin.x + 4 < origin.width;
  for (int row = begin; row < end; ++row) {
    SobelRow bottom[4];
    ReadSobelQuad(input + input_stride, bottom);
    std::uint8_t* row_output = output + row * origin.width;
    if (vector_row) {
      PackMagnitudeRow(top, middle, bottom, row_output);
    } else {
      StoreMagnitudeRow(top, middle, bottom, interior, row_output);
    }
    ShiftQuadRows(top, middle, bottom);
    input += input_stride;
  }
}

template <int BlockWidth, int BlockHeight, int RowsPerThread>
__global__ void SobelWide(const std::uint8_t* gray, std::uint8_t* output,
                          int width, int height) {
  constexpr int pixels = 4;
  constexpr int output_height = BlockHeight * RowsPerThread;
  constexpr int tile_width = BlockWidth * pixels + 2;
  constexpr int tile_height = output_height + 2;
  __shared__ std::uint8_t tile[tile_height * tile_width];

  const int origin_x = blockIdx.x * BlockWidth * pixels;
  const int origin_y = blockIdx.y * output_height;
  LoadCenterHalo<BlockWidth, BlockHeight, pixels>(
      tile, tile_width, tile_height, gray, width, height, origin_x, origin_y);
  __syncthreads();

  const int x = origin_x + threadIdx.x * pixels;
  const int y = origin_y + threadIdx.y * RowsPerThread;
  if (x >= width || y >= height) {
    return;
  }
  const int center =
      (threadIdx.y * RowsPerThread + 1) * tile_width + 1 + threadIdx.x * pixels;
  const QuadOrigin origin{width, height, x, y};
  WriteSobelQuad<RowsPerThread>(tile + center, tile_width,
                                output + RowIndex(y, x, width), origin);
}

template <int BlockWidth, int BlockHeight, int RowsPerThread>
void LaunchWide(const std::uint8_t* gray, std::uint8_t* output, int width,
                int height) {
  constexpr int output_width = BlockWidth * 4;
  constexpr int output_height = BlockHeight * RowsPerThread;
  const dim3 block(BlockWidth, BlockHeight);
  const dim3 grid((width + output_width - 1) / output_width,
                  (height + output_height - 1) / output_height);
  SobelWide<BlockWidth, BlockHeight, RowsPerThread>
      <<<grid, block>>>(gray, output, width, height);
}

[[noreturn]] void InvalidBlock(int block_x, int block_y) {
  std::fprintf(stderr, "неподдерживаемый размер блока: %dx%d\n", block_x,
               block_y);
  std::exit(2);
}

}  // namespace

void LaunchGrayscale(const std::uint8_t* rgb, std::uint8_t* gray, int width,
                     int height) {
  const dim3 block(32, 8);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  Grayscale<<<grid, block>>>(rgb, gray, width, height);
}

void LaunchSobelGlobal(const std::uint8_t* gray, std::uint8_t* output,
                       int width, int height, int block_x, int block_y) {
  const dim3 block(block_x, block_y);
  const dim3 grid((width + block_x - 1) / block_x,
                  (height + block_y - 1) / block_y);
  SobelGlobal<<<grid, block>>>(gray, output, width, height);
}

void LaunchSobelShared(const std::uint8_t* gray, std::uint8_t* output,
                       int width, int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchShared<8, 8>(gray, output, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchShared<16, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchShared<32, 8>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 16) {
    LaunchShared<32, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 32) {
    LaunchShared<32, 32>(gray, output, width, height);
  } else {
    InvalidBlock(block_x, block_y);
  }
}

void LaunchSobelSlide(const std::uint8_t* gray, std::uint8_t* output, int width,
                      int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchSlide<8, 8>(gray, output, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchSlide<16, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchSlide<32, 8>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 16) {
    LaunchSlide<32, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 32) {
    LaunchSlide<32, 32>(gray, output, width, height);
  } else {
    InvalidBlock(block_x, block_y);
  }
}

void LaunchSobelWide(const std::uint8_t* gray, std::uint8_t* output, int width,
                     int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchWide<8, 8, 8>(gray, output, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchWide<16, 16, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchWide<32, 8, 8>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 16) {
    LaunchWide<32, 16, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 32) {
    LaunchWide<32, 32, 8>(gray, output, width, height);
  } else {
    InvalidBlock(block_x, block_y);
  }
}
