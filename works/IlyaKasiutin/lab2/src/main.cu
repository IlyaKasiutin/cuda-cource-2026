#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "kernels.h"

struct Args {
  std::string input;
  std::string output;
  std::string mode = "tiled";
  int tile = 16;
  int repeats = 100;
  bool synthetic = false;
  bool bench = false;
  bool bank_bench = false;
  int m = 0;
  int k = 0;
  int n = 0;
};

struct HostData {
  int m = 0;
  int k = 0;
  int n = 0;
  std::vector<float> a;
  std::vector<float> b;
  std::vector<float> c;
};

struct Timings {
  float alloc_ms = 0.f;
  float h2d_ms = 0.f;
  float kernel_ms = 0.f;
  float d2h_ms = 0.f;
  float full_ms = 0.f;
  float cublas_ms = 0.f;
  double max_abs = 0.0;
  double max_ratio = 0.0;
  bool checked = false;
  bool ok = true;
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

void CheckCublas(cublasStatus_t status) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return;
  }
  std::cerr << "ошибка cuBLAS: " << cublasGetStatusString(status) << '\n';
  std::exit(1);
}

class GpuTimer {
 public:
  GpuTimer() {
    CheckCuda(cudaEventCreate(&start_));
    CheckCuda(cudaEventCreate(&stop_));
  }

  ~GpuTimer() {
    cudaEventDestroy(stop_);
    cudaEventDestroy(start_);
  }

  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  template <typename Fn>
  float Measure(Fn&& fn) {
    CheckCuda(cudaEventRecord(start_));
    fn();
    CheckCuda(cudaEventRecord(stop_));
    CheckCuda(cudaEventSynchronize(stop_));
    float ms = 0.f;
    CheckCuda(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

template <typename Fn>
float MeasureHostMs(Fn&& fn) {
  const auto t0 = std::chrono::steady_clock::now();
  fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<float, std::milli>(t1 - t0).count();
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
float MeasureMedian(GpuTimer& timer, int repeats, Fn&& fn) {
  for (int i = 0; i < 3; ++i) {
    fn();
  }
  CheckCuda(cudaDeviceSynchronize());
  std::vector<float> samples(repeats);
  for (float& sample : samples) {
    sample = timer.Measure(fn);
  }
  return MedianOf(samples);
}

void PrintHelp() {
  std::cout
      << "Использование:\n"
      << "  submission --input <путь> --output <путь> [--mode naive|tiled]\n"
      << "  submission --synthetic <M> <K> <N> --output <путь> [--bench]\n"
      << "  submission --bank-bench [--repeats <int>]\n"
      << "\n"
      << "Аргументы:\n"
      << "  --input <путь>     M K N, затем A (M x K) и B (K x N) по строкам\n"
      << "  --output <путь>    M N и C = A*B по строкам, 9 значащих цифр\n"
      << "  --mode <режим>     tiled (по умолчанию) или naive\n"
      << "  --tile <8|16|32>   сторона тайла или блока, по умолчанию 16\n"
      << "  --repeats <int>    повторы после прогрева, по умолчанию 100\n"
      << "  --synthetic M K N  построить вход на хосте, seed 42\n"
      << "  --bench            замер, cuBLAS и сравнение с FP64-эталоном\n"
      << "  --bank-bench       отдельный тест конфликтов банков\n"
      << "  --help             справка, код возврата 0\n"
      << "\n"
      << "Матрицы хранятся по строкам. Отрицательные размеры и нехватка чисел\n"
      << "дают код 2. Нулевой размер даёт нулевую матрицу без запуска ядра.\n"
      << "Полный цикл — H2D, ядро и D2H; cudaMalloc измеряется отдельно.\n"
      << "cuBLAS измеряется отдельно: педантичный FP32, без копирования.\n";
}

int ParseInt(const std::string& text) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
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

void ApplyArg(Args& args, int argc, char** argv, int& index) {
  const std::string arg = argv[index];
  if (arg == "--input") {
    args.input = NeedValue(argc, argv, index, arg);
  } else if (arg == "--output") {
    args.output = NeedValue(argc, argv, index, arg);
  } else if (arg == "--mode") {
    args.mode = NeedValue(argc, argv, index, arg);
  } else if (arg == "--tile") {
    args.tile = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (arg == "--repeats") {
    args.repeats = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (arg == "--bench") {
    args.bench = true;
  } else if (arg == "--bank-bench") {
    args.bank_bench = true;
  } else if (arg == "--synthetic") {
    if (index + 3 >= argc) {
      Fail(2, "нет M K N для --synthetic");
    }
    args.m = ParseInt(argv[++index]);
    args.k = ParseInt(argv[++index]);
    args.n = ParseInt(argv[++index]);
    args.synthetic = true;
  } else {
    Fail(2, "неизвестный аргумент: " + arg);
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
  if (args.mode != "naive" && args.mode != "tiled") {
    Fail(2, "режим должен быть naive или tiled");
  }
  if (args.tile != 8 && args.tile != 16 && args.tile != 32) {
    Fail(2, "tile должен быть 8, 16 или 32");
  }
  if (args.repeats <= 0) {
    Fail(2, "repeats должен быть больше нуля");
  }
  if (args.bank_bench) {
    return args;
  }
  if (args.output.empty()) {
    Fail(2, "нужен аргумент --output");
  }
  if (!args.synthetic && args.input.empty()) {
    Fail(2, "нужны аргументы --input и --output");
  }
  if (args.synthetic && (args.m < 0 || args.k < 0 || args.n < 0)) {
    Fail(2, "M, K и N не могут быть отрицательными");
  }
  return args;
}

void ReadMatrix(std::istream& in, std::vector<float>& values,
                std::size_t count) {
  values.resize(count);
  for (float& value : values) {
    if (!(in >> value)) {
      Fail(2, "недостаточно чисел");
    }
  }
}

void ReadInput(const std::string& path, HostData& data) {
  std::ifstream in(path);
  if (!in) {
    Fail(2, "не удалось открыть входной файл: " + path);
  }
  if (!(in >> data.m >> data.k >> data.n) || data.m < 0 || data.k < 0 ||
      data.n < 0) {
    Fail(2, "ожидались M K N");
  }
  ReadMatrix(in, data.a, static_cast<std::size_t>(data.m) * data.k);
  ReadMatrix(in, data.b, static_cast<std::size_t>(data.k) * data.n);
}

void FillSynthetic(HostData& data) {
  data.a.resize(static_cast<std::size_t>(data.m) * data.k);
  data.b.resize(static_cast<std::size_t>(data.k) * data.n);
  std::mt19937 rng(42);
  auto next = [&]() {
    return (static_cast<int>(rng() % 20001) - 10000) / 10000.f;
  };
  for (float& value : data.a) {
    value = next();
  }
  for (float& value : data.b) {
    value = next();
  }
}

HostData Load(const Args& args) {
  HostData data;
  if (args.synthetic) {
    data.m = args.m;
    data.k = args.k;
    data.n = args.n;
    FillSynthetic(data);
  } else {
    ReadInput(args.input, data);
  }
  data.c.assign(static_cast<std::size_t>(data.m) * data.n, 0.f);
  return data;
}

void WriteOutput(const std::string& path, const HostData& data) {
  std::ofstream out(path);
  if (!out) {
    Fail(1, "не удалось открыть файл результата: " + path);
  }
  out << std::setprecision(9) << data.m << ' ' << data.n << '\n';
  for (int row = 0; row < data.m; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * data.n;
    for (int col = 0; col < data.n; ++col) {
      if (col > 0) {
        out << ' ';
      }
      out << data.c[base + col];
    }
    out << '\n';
  }
}

double Gflops(int m, int k, int n, float ms) {
  if (ms <= 0.f) {
    return 0.0;
  }
  return (2.0 * m * k * n) / (ms * 1.0e6);
}

void CallCublas(cublasHandle_t handle, const float* a, const float* b, float* c,
                int m, int k, int n) {
  const float alpha = 1.f;
  const float beta = 0.f;
  CheckCublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b,
                           CUDA_R_32F, n, a, CUDA_R_32F, k, &beta, c,
                           CUDA_R_32F, n, CUBLAS_COMPUTE_32F_PEDANTIC,
                           CUBLAS_GEMM_DEFAULT));
}

void CallCublasFp64(cublasHandle_t handle, const double* a, const double* b,
                    double* c, int m, int k, int n) {
  const double alpha = 1.0;
  const double beta = 0.0;
  CheckCublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b,
                          n, a, k, &beta, c, n));
}

double Gamma(long long terms, double unit) {
  const double product = terms * unit;
  return product / (1.0 - product);
}

void Compare(const std::vector<float>& got, const std::vector<double>& ref,
             const std::vector<double>& scale, int k, Timings& timings) {
  const double g32 = Gamma(2LL * k, 0x1p-24);
  const double g64 = Gamma(2LL * k, 0x1p-53);
  const double factor = g32 * (1.0 + g64) + g64;
  timings.checked = true;
  timings.ok = true;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) ||
        !std::isfinite(scale[i]) || scale[i] < 0.0) {
      timings.ok = false;
      timings.max_abs = std::numeric_limits<double>::infinity();
      timings.max_ratio = timings.max_abs;
      continue;
    }
    const double diff = std::fabs(got[i] - ref[i]);
    const double bound = factor * scale[i];
    timings.max_abs = std::max(timings.max_abs, diff);
    if (bound > 0.0) {
      timings.max_ratio = std::max(timings.max_ratio, diff / bound);
    } else if (diff != 0.0) {
      timings.max_ratio = std::numeric_limits<double>::infinity();
    }
    if (diff > bound) {
      timings.ok = false;
    }
  }
}

void CheckAccuracy(cublasHandle_t handle, const HostData& data,
                   Timings& timings) {
  std::vector<double> ha(data.a.begin(), data.a.end());
  std::vector<double> hb(data.b.begin(), data.b.end());
  std::vector<double> ref(data.c.size());
  std::vector<double> scale(data.c.size());
  double* da = nullptr;
  double* db = nullptr;
  double* dc = nullptr;
  const std::size_t a_bytes = ha.size() * sizeof(double);
  const std::size_t b_bytes = hb.size() * sizeof(double);
  const std::size_t c_bytes = ref.size() * sizeof(double);
  CheckCuda(cudaMalloc(&da, a_bytes));
  CheckCuda(cudaMalloc(&db, b_bytes));
  CheckCuda(cudaMalloc(&dc, c_bytes));

  CheckCuda(cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice));
  CheckCuda(cudaMemcpy(db, hb.data(), b_bytes, cudaMemcpyHostToDevice));
  CallCublasFp64(handle, da, db, dc, data.m, data.k, data.n);
  CheckCuda(cudaMemcpy(ref.data(), dc, c_bytes, cudaMemcpyDeviceToHost));

  for (double& v : ha) {
    v = std::fabs(v);
  }
  for (double& v : hb) {
    v = std::fabs(v);
  }
  CheckCuda(cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice));
  CheckCuda(cudaMemcpy(db, hb.data(), b_bytes, cudaMemcpyHostToDevice));
  CallCublasFp64(handle, da, db, dc, data.m, data.k, data.n);
  CheckCuda(cudaMemcpy(scale.data(), dc, c_bytes, cudaMemcpyDeviceToHost));

  Compare(data.c, ref, scale, data.k, timings);
  cudaFree(dc);
  cudaFree(db);
  cudaFree(da);
}

void PrintSummary(const Args& args, const HostData& data,
                  const Timings& timings) {
  std::cout << std::setprecision(9) << "mode=" << args.mode
            << " tile=" << args.tile << " m=" << data.m << " k=" << data.k
            << " n=" << data.n << " alloc_ms=" << timings.alloc_ms
            << " h2d_ms=" << timings.h2d_ms
            << " kernel_ms=" << timings.kernel_ms
            << " d2h_ms=" << timings.d2h_ms << " full_ms=" << timings.full_ms
            << " gflops=" << Gflops(data.m, data.k, data.n, timings.kernel_ms)
            << " cublas_ms=" << timings.cublas_ms << " cublas_gflops="
            << Gflops(data.m, data.k, data.n, timings.cublas_ms)
            << " max_abs=" << timings.max_abs
            << " max_ratio=" << timings.max_ratio
            << " ok=" << (timings.ok ? 1 : 0) << '\n';
}

void RunLibraryBench(GpuTimer& timer, const float* a, const float* b,
                     float* ref, const Args& args, const HostData& data,
                     Timings& timings) {
  cublasHandle_t handle = nullptr;
  CheckCublas(cublasCreate(&handle));
  timings.cublas_ms = MeasureMedian(timer, args.repeats, [&]() {
    CallCublas(handle, a, b, ref, data.m, data.k, data.n);
  });
  CheckAccuracy(handle, data, timings);
  cublasDestroy(handle);
  PrintSummary(args, data, timings);
}

void Run(const Args& args, HostData& data, Timings& timings) {
  if (data.m == 0 || data.k == 0 || data.n == 0) {
    return;
  }
  const std::size_t a_bytes = data.a.size() * sizeof(float);
  const std::size_t b_bytes = data.b.size() * sizeof(float);
  const std::size_t c_bytes = data.c.size() * sizeof(float);
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  float* ref = nullptr;

  GpuTimer timer;
  timings.alloc_ms = MeasureHostMs([&]() {
    CheckCuda(cudaMalloc(&a, a_bytes));
    CheckCuda(cudaMalloc(&b, b_bytes));
    CheckCuda(cudaMalloc(&c, c_bytes));
    if (args.bench) {
      CheckCuda(cudaMalloc(&ref, c_bytes));
    }
  });

  timings.h2d_ms = timer.Measure([&]() {
    CheckCuda(cudaMemcpy(a, data.a.data(), a_bytes, cudaMemcpyHostToDevice));
    CheckCuda(cudaMemcpy(b, data.b.data(), b_bytes, cudaMemcpyHostToDevice));
  });

  const auto launch = args.mode == "tiled" ? LaunchTiled : LaunchNaive;
  auto run_kernel = [&]() {
    launch(a, b, c, data.m, data.k, data.n, args.tile);
    CheckCuda(cudaGetLastError());
  };

  if (args.bench) {
    timings.kernel_ms = MeasureMedian(timer, args.repeats, run_kernel);
  } else {
    run_kernel();
  }

  timings.d2h_ms = timer.Measure([&]() {
    CheckCuda(cudaMemcpy(data.c.data(), c, c_bytes, cudaMemcpyDeviceToHost));
  });
  timings.full_ms = timings.h2d_ms + timings.kernel_ms + timings.d2h_ms;

  if (args.bench) {
    RunLibraryBench(timer, a, b, ref, args, data, timings);
  }

  cudaFree(ref);
  cudaFree(c);
  cudaFree(b);
  cudaFree(a);
}

void RunBankBench(int repeats) {
  constexpr int kTiles = 1024;
  constexpr int kIters = 1024;
  constexpr std::size_t kOutCount = static_cast<std::size_t>(kTiles) * 32;
  std::vector<float> input(kOutCount * 32);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i % 32);
  }

  float* d_input = nullptr;
  float* d_output = nullptr;
  CheckCuda(cudaMalloc(&d_input, input.size() * sizeof(float)));
  CheckCuda(cudaMalloc(&d_output, kOutCount * sizeof(float)));
  CheckCuda(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float),
                       cudaMemcpyHostToDevice));

  GpuTimer timer;
  auto run_bank = [&](bool padded) {
    LaunchBankRead(d_input, d_output, kTiles, kIters, padded);
    CheckCuda(cudaGetLastError());
  };
  const float conflict_ms =
      MeasureMedian(timer, repeats, [&]() { run_bank(false); });
  const float padded_ms =
      MeasureMedian(timer, repeats, [&]() { run_bank(true); });

  auto check = [&](bool padded) {
    run_bank(padded);
    std::vector<float> out(kOutCount);
    CheckCuda(cudaMemcpy(out.data(), d_output, kOutCount * sizeof(float),
                         cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < out.size(); ++i) {
      if (out[i] != input[i * 32] * kIters) {
        return false;
      }
    }
    return true;
  };
  const bool ok = check(false) && check(true);
  cudaFree(d_output);
  cudaFree(d_input);

  std::cout << std::setprecision(9) << "bank conflict_ms=" << conflict_ms
            << " padded_ms=" << padded_ms << " ok=" << (ok ? 1 : 0) << '\n';
  if (!ok) {
    Fail(1, "тест банков дал неверный результат");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = ParseArgs(argc, argv);
  if (args.bank_bench) {
    RunBankBench(args.repeats);
    return 0;
  }
  HostData data = Load(args);
  Timings timings;
  Run(args, data, timings);
  WriteOutput(args.output, data);
  if (timings.checked && !timings.ok) {
    Fail(1, "результат выходит за допуск");
  }
  return 0;
}
