#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "image.h"
#include "kernels.h"

struct Args {
  std::string input;
  std::string output;
  std::string mode = "global";
  int block_x = 16;
  int block_y = 16;
  int repeats = 100;
  bool synthetic = false;
  bool bench = false;
  int width = 0;
  int height = 0;
};

struct Timings {
  float read_ms = 0.f;
  float h2d_ms = 0.f;
  float gray_ms = 0.f;
  float kernel_ms = 0.f;
  float d2h_ms = 0.f;
  float write_ms = 0.f;
};

namespace {

void Fail(int code, const std::string& message) {
  std::cerr << message << '\n';
  std::exit(code);
}

void CheckCuda(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::cerr << "ошибка CUDA: " << cudaGetErrorString(status) << '\n';
  std::exit(1);
}

template <typename T>
class DeviceBuffer {
 public:
  T* data = nullptr;

  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ > 0) {
      CheckCuda(cudaMalloc(&data, count_ * sizeof(T)));
    }
  }

  ~DeviceBuffer() {
    if (data != nullptr) {
      cudaFree(data);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Upload(const T* host) const {
    CheckCuda(
        cudaMemcpy(data, host, count_ * sizeof(T), cudaMemcpyHostToDevice));
  }

  void Download(T* host) const {
    CheckCuda(
        cudaMemcpy(host, data, count_ * sizeof(T), cudaMemcpyDeviceToHost));
  }

 private:
  std::size_t count_ = 0;
};

float ElapsedMs(cudaEvent_t start, cudaEvent_t stop) {
  CheckCuda(cudaEventSynchronize(stop));
  float elapsed_ms = 0.f;
  CheckCuda(cudaEventElapsedTime(&elapsed_ms, start, stop));
  return elapsed_ms;
}

float MedianOf(std::vector<float> values) {
  if (values.empty()) {
    return 0.f;
  }
  std::sort(values.begin(), values.end());
  const std::size_t count = values.size();
  if (count % 2 == 1) {
    return values[count / 2];
  }
  return 0.5f * (values[count / 2 - 1] + values[count / 2]);
}

template <typename Fn>
float MeasureMedianMs(cudaEvent_t start, cudaEvent_t stop, int repeats,
                      Fn launch) {
  for (int i = 0; i < 3; ++i) {
    launch();
    CheckCuda(cudaGetLastError());
  }
  CheckCuda(cudaDeviceSynchronize());
  std::vector<float> samples(static_cast<std::size_t>(repeats));
  for (float& sample : samples) {
    CheckCuda(cudaEventRecord(start));
    launch();
    CheckCuda(cudaGetLastError());
    CheckCuda(cudaEventRecord(stop));
    sample = ElapsedMs(start, stop);
  }
  return MedianOf(samples);
}

void PrintHelp() {
  std::cout
      << "Использование:\n"
      << "  submission --input <путь> --output <путь>\n"
      << "             [--mode global|shared|slide|wide]\n"
      << "  submission --synthetic <W> <H> --output <путь> [--bench]\n"
      << "\n"
      << "Аргументы:\n"
      << "  --input <путь>     8-битный PNG без прозрачности, RGB или серый\n"
      << "  --output <путь>    одноканальный 8-битный PNG без прозрачности\n"
      << "  --mode <режим>     global (по умолчанию), shared, slide или "
         "wide\n"
      << "  --block <Bx>x<By>  8x8, 16x16, 32x8, 32x16 или 32x32, по умолчанию "
         "16x16\n"
      << "  --repeats <int>    повторы ядра после прогрева, по умолчанию 100\n"
      << "  --synthetic W H    серый кадр на хосте, генератор с seed 42\n"
      << "  --bench            времена этапов; фильтр — только ядро Собеля\n"
      << "  --help             справка, код возврата 0\n"
      << "\n"
      << "Рамка результата равна нулю. Если сторона меньше 3, нули везде.\n"
      << "Неверный аргумент или вход — код 2. Ошибка CUDA или записи — код "
         "1.\n";
}

int ParseInt(const std::string& text) {
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0' || errno == ERANGE ||
      value < std::numeric_limits<int>::min() ||
      value > std::numeric_limits<int>::max()) {
    Fail(2, "ожидалось целое число, получено: " + text);
  }
  return static_cast<int>(value);
}

std::string NeedValue(int argc, char** argv, int& index,
                      const std::string& arg) {
  if (index + 1 >= argc) {
    Fail(2, "нет значения для " + arg);
  }
  return std::string(argv[++index]);
}

bool ParseBlock(const std::string& text, int& block_x, int& block_y) {
  const std::size_t separator = text.find('x');
  if (separator == std::string::npos ||
      text.find('x', separator + 1) != std::string::npos) {
    return false;
  }
  const std::string left = text.substr(0, separator);
  const std::string right = text.substr(separator + 1);
  if (left.empty() || right.empty()) {
    return false;
  }
  block_x = ParseInt(left);
  block_y = ParseInt(right);
  return true;
}

bool AllowedBlock(int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    return true;
  }
  if (block_x == 16 && block_y == 16) {
    return true;
  }
  if (block_x == 32 && block_y == 8) {
    return true;
  }
  if (block_x == 32 && block_y == 16) {
    return true;
  }
  return block_x == 32 && block_y == 32;
}

void ApplyArg(Args& args, int argc, char** argv, int& index) {
  const std::string arg = argv[index];
  if (arg == "--input") {
    args.input = NeedValue(argc, argv, index, arg);
  } else if (arg == "--output") {
    args.output = NeedValue(argc, argv, index, arg);
  } else if (arg == "--mode") {
    args.mode = NeedValue(argc, argv, index, arg);
  } else if (arg == "--block") {
    const std::string text = NeedValue(argc, argv, index, arg);
    if (!ParseBlock(text, args.block_x, args.block_y)) {
      Fail(2, "block задаётся как <Bx>x<By>, например 16x16");
    }
  } else if (arg == "--repeats") {
    args.repeats = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (arg == "--bench") {
    args.bench = true;
  } else if (arg == "--synthetic") {
    if (index + 2 >= argc) {
      Fail(2, "нет W H для --synthetic");
    }
    args.width = ParseInt(argv[++index]);
    args.height = ParseInt(argv[++index]);
    args.synthetic = true;
  } else {
    Fail(2, "неизвестный аргумент: " + arg);
  }
}

void Validate(const Args& args) {
  if (args.mode != "global" && args.mode != "shared" && args.mode != "slide" &&
      args.mode != "wide") {
    Fail(2, "режим должен быть global, shared, slide или wide");
  }
  if (!AllowedBlock(args.block_x, args.block_y)) {
    Fail(2, "block должен быть 8x8, 16x16, 32x8, 32x16 или 32x32");
  }
  if (args.repeats <= 0) {
    Fail(2, "repeats должен быть больше нуля");
  }
  if (args.output.empty()) {
    Fail(2, "нужен аргумент --output");
  }
  if (args.synthetic && !args.input.empty()) {
    Fail(2, "нельзя одновременно задать --input и --synthetic");
  }
  if (!args.synthetic && args.input.empty()) {
    Fail(2, "нужны аргументы --input и --output");
  }
  if (args.synthetic && (args.width <= 0 || args.height <= 0)) {
    Fail(2, "W и H должны быть больше нуля");
  }
}

Args ParseArgs(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--help") {
      PrintHelp();
      std::exit(0);
    }
  }
  Args args;
  for (int i = 1; i < argc; ++i) {
    ApplyArg(args, argc, argv, i);
  }
  Validate(args);
  return args;
}

void FillSynthetic(Image& image, int width, int height) {
  image.width = width;
  image.height = height;
  image.channels = 1;
  image.pixels.resize(static_cast<std::size_t>(width) * height);
  std::uint32_t state = 42;
  for (std::uint8_t& pixel : image.pixels) {
    state = state * 1664525u + 1013904223u;
    pixel = static_cast<std::uint8_t>(state >> 24);
  }
}

float LoadImage(const Args& args, Image& image) {
  const auto start_time = std::chrono::steady_clock::now();
  if (args.synthetic) {
    FillSynthetic(image, args.width, args.height);
  } else {
    std::string error;
    if (!LoadPng(args.input, image, error)) {
      Fail(2, error);
    }
  }
  const auto end_time = std::chrono::steady_clock::now();
  return std::chrono::duration<float, std::milli>(end_time - start_time)
      .count();
}

float WriteImage(const Args& args, const Image& image,
                 const std::vector<std::uint8_t>& output) {
  const auto start_time = std::chrono::steady_clock::now();
  std::string error;
  if (!SaveGrayPng(args.output, output, image.width, image.height, error)) {
    Fail(1, error);
  }
  const auto end_time = std::chrono::steady_clock::now();
  return std::chrono::duration<float, std::milli>(end_time - start_time)
      .count();
}

void LaunchFilter(const Args& args, const std::uint8_t* gray,
                  std::uint8_t* output, int width, int height) {
  if (args.mode == "shared") {
    LaunchSobelShared(gray, output, width, height, args.block_x, args.block_y);
    return;
  }
  if (args.mode == "slide") {
    LaunchSobelSlide(gray, output, width, height, args.block_x, args.block_y);
    return;
  }
  if (args.mode == "wide") {
    LaunchSobelWide(gray, output, width, height, args.block_x, args.block_y);
    return;
  }
  LaunchSobelGlobal(gray, output, width, height, args.block_x, args.block_y);
}

void RunSimple(const Args& args, const Image& image,
               std::vector<std::uint8_t>& output) {
  const std::size_t pixel_count = output.size();
  DeviceBuffer<std::uint8_t> d_input(image.pixels.size());
  DeviceBuffer<std::uint8_t> d_gray(image.channels == 3 ? pixel_count : 0);
  DeviceBuffer<std::uint8_t> d_output(pixel_count);

  d_input.Upload(image.pixels.data());
  const std::uint8_t* gray = d_input.data;
  if (image.channels == 3) {
    LaunchGrayscale(d_input.data, d_gray.data, image.width, image.height);
    CheckCuda(cudaGetLastError());
    gray = d_gray.data;
  }
  LaunchFilter(args, gray, d_output.data, image.width, image.height);
  CheckCuda(cudaGetLastError());
  d_output.Download(output.data());
}

void RunBench(const Args& args, const Image& image,
              std::vector<std::uint8_t>& output, Timings& timings) {
  const std::size_t pixel_count = output.size();
  DeviceBuffer<std::uint8_t> d_input(image.pixels.size());
  DeviceBuffer<std::uint8_t> d_gray(image.channels == 3 ? pixel_count : 0);
  DeviceBuffer<std::uint8_t> d_output(pixel_count);

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CheckCuda(cudaEventCreate(&start));
  CheckCuda(cudaEventCreate(&stop));

  CheckCuda(cudaEventRecord(start));
  d_input.Upload(image.pixels.data());
  CheckCuda(cudaEventRecord(stop));
  timings.h2d_ms = ElapsedMs(start, stop);

  const std::uint8_t* gray = d_input.data;
  if (image.channels == 3) {
    timings.gray_ms = MeasureMedianMs(start, stop, args.repeats, [&]() {
      LaunchGrayscale(d_input.data, d_gray.data, image.width, image.height);
    });
    gray = d_gray.data;
  }
  timings.kernel_ms = MeasureMedianMs(start, stop, args.repeats, [&]() {
    LaunchFilter(args, gray, d_output.data, image.width, image.height);
  });

  CheckCuda(cudaEventRecord(start));
  d_output.Download(output.data());
  CheckCuda(cudaEventRecord(stop));
  timings.d2h_ms = ElapsedMs(start, stop);

  CheckCuda(cudaEventDestroy(stop));
  CheckCuda(cudaEventDestroy(start));
}

void PrintSummary(const Args& args, const Image& image,
                  const Timings& timings) {
  std::cout << std::setprecision(9) << "mode=" << args.mode
            << " block=" << args.block_x << "x" << args.block_y
            << " w=" << image.width << " h=" << image.height
            << " read_ms=" << timings.read_ms << " h2d_ms=" << timings.h2d_ms
            << " gray_ms=" << timings.gray_ms
            << " kernel_ms=" << timings.kernel_ms
            << " d2h_ms=" << timings.d2h_ms << " write_ms=" << timings.write_ms
            << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = ParseArgs(argc, argv);
  Image image;
  Timings timings;
  timings.read_ms = LoadImage(args, image);
  const std::size_t pixel_count =
      static_cast<std::size_t>(image.width) * image.height;
  std::vector<std::uint8_t> output(pixel_count);
  if (args.bench) {
    RunBench(args, image, output, timings);
  } else {
    RunSimple(args, image, output);
  }
  timings.write_ms = WriteImage(args, image, output);
  if (args.bench) {
    PrintSummary(args, image, timings);
  }
  return 0;
}
