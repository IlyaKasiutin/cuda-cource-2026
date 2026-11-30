#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <string>
#include <vector>

#include "kernels.h"

struct Args {
  std::string input;
  std::string output;
  std::string mode = "tiled";
  std::string csv;
  int tile = 16;
  int repeats = 10;
  bool synthetic = false;
  bool check = false;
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

void PrintHelp() {
  std::cout
      << "Использование:\n"
      << "  submission --input <путь> --output <путь> [--mode naive|tiled]\n"
      << "  submission --synthetic <M> <K> <N> --output <путь>\n"
      << "\n"
      << "Аргументы:\n"
      << "  --input <путь>     M K N, затем A (M x K) и B (K x N) по строкам\n"
      << "  --output <путь>    M N и C = A*B по строкам, 9 значащих цифр\n"
      << "  --mode <режим>     tiled (по умолчанию) или naive\n"
      << "  --tile <8|16|32>   сторона тайла или блока, по умолчанию 16\n"
      << "  --repeats <int>    повторы после прогрева, по умолчанию 10\n"
      << "  --csv <путь>       дописать медиану замеров и ошибку против FP64\n"
      << "  --synthetic M K N  построить вход на хосте, seed 42\n"
      << "  --check            сравнить C с cublasDgemm и порогом gamma\n"
      << "  --bank-bench       отдельный тест конфликтов банков\n"
      << "  --help             справка, код возврата 0\n"
      << "\n"
      << "Матрицы хранятся по строкам. Отрицательные размеры и нехватка чисел\n"
      << "дают код 2. Нулевой размер даёт нулевую матрицу без запуска ядра.\n"
      << "Полный цикл в CSV — H2D, ядро и D2H. cudaMalloc в него не входит.\n"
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
  } else if (arg == "--csv") {
    args.csv = NeedValue(argc, argv, index, arg);
  } else if (arg == "--check") {
    args.check = true;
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

std::size_t Elements(int rows, int cols) {
  return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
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
  in.imbue(std::locale::classic());
  if (!(in >> data.m >> data.k >> data.n) || data.m < 0 || data.k < 0 ||
      data.n < 0) {
    Fail(2, "ожидались M K N");
  }
  ReadMatrix(in, data.a, Elements(data.m, data.k));
  ReadMatrix(in, data.b, Elements(data.k, data.n));
}

float NextSynthetic(std::mt19937& rng) {
  const int bucket = static_cast<int>(rng() % 20001) - 10000;
  return static_cast<float>(bucket) / 10000.f;
}

void FillSynthetic(HostData& data) {
  data.a.resize(Elements(data.m, data.k));
  data.b.resize(Elements(data.k, data.n));
  std::mt19937 rng(42);
  for (float& value : data.a) {
    value = NextSynthetic(rng);
  }
  for (float& value : data.b) {
    value = NextSynthetic(rng);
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
  data.c.assign(Elements(data.m, data.n), 0.f);
  return data;
}

void WriteOutput(const std::string& path, const HostData& data) {
  std::ofstream out(path);
  if (!out) {
    Fail(1, "не удалось открыть файл результата: " + path);
  }
  out.imbue(std::locale::classic());
  out << std::setprecision(9);
  out << data.m << ' ' << data.n << '\n';
  for (int row = 0; row < data.m; ++row) {
    const std::size_t base =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(data.n);
    for (int col = 0; col < data.n; ++col) {
      if (col > 0) {
        out << ' ';
      }
      out << data.c[base + static_cast<std::size_t>(col)];
    }
    out << '\n';
  }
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
  std::cerr << "ошибка cuBLAS: " << static_cast<int>(status) << '\n';
  std::exit(1);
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

double Gflops(int m, int k, int n, float ms) {
  if (!(ms > 0.f)) {
    return 0.0;
  }
  const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(k) *
                       static_cast<double>(n);
  return flops / (static_cast<double>(ms) * 1.0e6);
}

void Launch(const float* a, const float* b, float* c, int m, int k, int n,
            int tile, bool tiled) {
  if (tiled) {
    LaunchTiled(a, b, c, m, k, n, tile);
  } else {
    LaunchNaive(a, b, c, m, k, n, tile);
  }
}

float TimeLaunch(cudaEvent_t start, cudaEvent_t stop, const float* a,
                 const float* b, float* c, int m, int k, int n, int tile,
                 bool tiled) {
  CheckCuda(cudaEventRecord(start));
  Launch(a, b, c, m, k, n, tile, tiled);
  CheckCuda(cudaEventRecord(stop));
  CheckCuda(cudaEventSynchronize(stop));
  CheckCuda(cudaGetLastError());
  float ms = 0.f;
  CheckCuda(cudaEventElapsedTime(&ms, start, stop));
  return ms;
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

float TimeCublas(cudaEvent_t start, cudaEvent_t stop, cublasHandle_t handle,
                 const float* a, const float* b, float* c, int m, int k,
                 int n) {
  CheckCuda(cudaEventRecord(start));
  CallCublas(handle, a, b, c, m, k, n);
  CheckCuda(cudaEventRecord(stop));
  CheckCuda(cudaEventSynchronize(stop));
  float ms = 0.f;
  CheckCuda(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}

double Gamma(long long terms, double unit) {
  const double product = static_cast<double>(terms) * unit;
  return product / (1.0 - product);
}

void Compare(const std::vector<float>& got, const std::vector<double>& ref,
             const std::vector<double>& scale, int k, Timings& timings) {
  const double factor =
      Gamma(2LL * k, 0x1p-24) * (1.0 + Gamma(2LL * k, 0x1p-53)) +
      Gamma(2LL * k, 0x1p-53);
  timings.checked = true;
  timings.ok = true;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) ||
        !(scale[i] >= 0.0)) {
      timings.ok = false;
      timings.max_abs = std::numeric_limits<double>::infinity();
      timings.max_ratio = timings.max_abs;
      continue;
    }
    const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
    timings.max_abs = std::max(timings.max_abs, diff);
    const double bound = factor * scale[i];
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

std::vector<double> AsDouble(const std::vector<float>& src, bool absolute) {
  std::vector<double> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    const double value = src[i];
    out[i] = absolute ? std::fabs(value) : value;
  }
  return out;
}

void UploadDouble(double* dst, const std::vector<double>& src) {
  CheckCuda(cudaMemcpy(dst, src.data(), src.size() * sizeof(double),
                       cudaMemcpyHostToDevice));
}

std::vector<double> DownloadDouble(const double* src, std::size_t count) {
  std::vector<double> host(count);
  CheckCuda(cudaMemcpy(host.data(), src, count * sizeof(double),
                       cudaMemcpyDeviceToHost));
  return host;
}

void GemmFp64(cublasHandle_t handle, const double* a, const double* b,
              double* c, int m, int k, int n) {
  const double alpha = 1.0;
  const double beta = 0.0;
  CheckCublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b,
                          n, a, k, &beta, c, n));
  CheckCuda(cudaDeviceSynchronize());
}

void CheckDouble(cublasHandle_t handle, const HostData& data,
                 Timings& timings) {
  double* a = nullptr;
  double* b = nullptr;
  double* c = nullptr;
  CheckCuda(cudaMalloc(&a, data.a.size() * sizeof(double)));
  CheckCuda(cudaMalloc(&b, data.b.size() * sizeof(double)));
  CheckCuda(cudaMalloc(&c, data.c.size() * sizeof(double)));
  UploadDouble(a, AsDouble(data.a, false));
  UploadDouble(b, AsDouble(data.b, false));
  GemmFp64(handle, a, b, c, data.m, data.k, data.n);
  const std::vector<double> ref = DownloadDouble(c, data.c.size());
  UploadDouble(a, AsDouble(data.a, true));
  UploadDouble(b, AsDouble(data.b, true));
  GemmFp64(handle, a, b, c, data.m, data.k, data.n);
  const std::vector<double> scale = DownloadDouble(c, data.c.size());
  Compare(data.c, ref, scale, data.k, timings);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
}

void PrintSummary(const Args& args, const HostData& data,
                  const Timings& timings) {
  std::cout << std::setprecision(9);
  std::cout << "mode=" << args.mode << " tile=" << args.tile << " m=" << data.m
            << " k=" << data.k << " n=" << data.n
            << " alloc_ms=" << timings.alloc_ms << " h2d_ms=" << timings.h2d_ms
            << " kernel_ms=" << timings.kernel_ms
            << " d2h_ms=" << timings.d2h_ms << " full_ms=" << timings.full_ms
            << " gflops=" << Gflops(data.m, data.k, data.n, timings.kernel_ms)
            << " cublas_ms=" << timings.cublas_ms << " cublas_gflops="
            << Gflops(data.m, data.k, data.n, timings.cublas_ms)
            << " max_abs=" << timings.max_abs
            << " max_ratio=" << timings.max_ratio
            << " ok=" << (timings.ok ? 1 : 0) << '\n';
}

void TimeKernels(cudaEvent_t start, cudaEvent_t stop, float* a, float* b,
                 float* c, const Args& args, const HostData& data, bool bench,
                 Timings& timings) {
  const bool tiled = args.mode == "tiled";
  if (!bench) {
    Launch(a, b, c, data.m, data.k, data.n, args.tile, tiled);
    return;
  }
  for (int i = 0; i < 3; ++i) {
    Launch(a, b, c, data.m, data.k, data.n, args.tile, tiled);
  }
  std::vector<float> samples(static_cast<std::size_t>(args.repeats));
  for (int i = 0; i < args.repeats; ++i) {
    samples[static_cast<std::size_t>(i)] = TimeLaunch(
        start, stop, a, b, c, data.m, data.k, data.n, args.tile, tiled);
  }
  timings.kernel_ms = MedianOf(samples);
}

void TimeLibrary(cudaEvent_t start, cudaEvent_t stop, float* a, float* b,
                 float* ref, const Args& args, HostData& data,
                 Timings& timings) {
  cublasHandle_t handle = nullptr;
  CheckCublas(cublasCreate(&handle));
  for (int i = 0; i < 3; ++i) {
    CallCublas(handle, a, b, ref, data.m, data.k, data.n);
  }
  CheckCuda(cudaDeviceSynchronize());
  std::vector<float> samples(static_cast<std::size_t>(args.repeats));
  for (int i = 0; i < args.repeats; ++i) {
    samples[static_cast<std::size_t>(i)] =
        TimeCublas(start, stop, handle, a, b, ref, data.m, data.k, data.n);
  }
  timings.cublas_ms = MedianOf(samples);
  CheckDouble(handle, data, timings);
  cublasDestroy(handle);
  PrintSummary(args, data, timings);
}

void Run(const Args& args, HostData& data, Timings& timings) {
  if (data.m == 0 || data.k == 0 || data.n == 0) {
    return;
  }
  const bool bench = args.check || !args.csv.empty();
  const std::size_t a_bytes = data.a.size() * sizeof(float);
  const std::size_t b_bytes = data.b.size() * sizeof(float);
  const std::size_t c_bytes = data.c.size() * sizeof(float);
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  float* ref = nullptr;
  cudaEvent_t ev[4] = {};

  for (cudaEvent_t& event : ev) {
    CheckCuda(cudaEventCreate(&event));
  }
  CheckCuda(cudaEventRecord(ev[0]));
  CheckCuda(cudaMalloc(&a, a_bytes));
  CheckCuda(cudaMalloc(&b, b_bytes));
  CheckCuda(cudaMalloc(&c, c_bytes));
  if (bench) {
    CheckCuda(cudaMalloc(&ref, c_bytes));
  }
  CheckCuda(cudaEventRecord(ev[1]));
  CheckCuda(cudaEventSynchronize(ev[1]));
  CheckCuda(cudaEventElapsedTime(&timings.alloc_ms, ev[0], ev[1]));

  CheckCuda(cudaEventRecord(ev[0]));
  CheckCuda(cudaMemcpy(a, data.a.data(), a_bytes, cudaMemcpyHostToDevice));
  CheckCuda(cudaMemcpy(b, data.b.data(), b_bytes, cudaMemcpyHostToDevice));
  CheckCuda(cudaEventRecord(ev[1]));
  CheckCuda(cudaEventSynchronize(ev[1]));
  CheckCuda(cudaEventElapsedTime(&timings.h2d_ms, ev[0], ev[1]));

  TimeKernels(ev[0], ev[1], a, b, c, args, data, bench, timings);

  CheckCuda(cudaEventRecord(ev[0]));
  CheckCuda(cudaMemcpy(data.c.data(), c, c_bytes, cudaMemcpyDeviceToHost));
  CheckCuda(cudaEventRecord(ev[1]));
  CheckCuda(cudaEventSynchronize(ev[1]));
  CheckCuda(cudaEventElapsedTime(&timings.d2h_ms, ev[0], ev[1]));
  timings.full_ms = timings.h2d_ms + timings.kernel_ms + timings.d2h_ms;
  if (bench) {
    TimeLibrary(ev[0], ev[1], a, b, ref, args, data, timings);
  }

  for (cudaEvent_t event : ev) {
    cudaEventDestroy(event);
  }
  cudaFree(ref);
  cudaFree(c);
  cudaFree(b);
  cudaFree(a);
}

void WriteCsv(const std::string& path, const Args& args, const HostData& data,
              const Timings& timings) {
  bool header = true;
  std::ifstream existing(path);
  if (existing) {
    existing.seekg(0, std::ios::end);
    header = existing.tellg() == 0;
  }
  std::ofstream out(path, std::ios::app);
  if (!out) {
    Fail(1, "не удалось открыть CSV: " + path);
  }
  out.imbue(std::locale::classic());
  out << std::setprecision(9);
  if (header) {
    out << "kind,mode,m,k,n,tile,alloc_ms,h2d_ms,kernel_ms,d2h_ms,full_ms,"
           "gflops,cublas_ms,cublas_gflops,max_abs,max_ratio\n";
  }
  out << "gemm," << args.mode << ',' << data.m << ',' << data.k << ',' << data.n
      << ',' << args.tile << ',' << timings.alloc_ms << ',' << timings.h2d_ms
      << ',' << timings.kernel_ms << ',' << timings.d2h_ms << ','
      << timings.full_ms << ','
      << Gflops(data.m, data.k, data.n, timings.kernel_ms) << ','
      << timings.cublas_ms << ','
      << Gflops(data.m, data.k, data.n, timings.cublas_ms) << ','
      << timings.max_abs << ',' << timings.max_ratio << '\n';
}

void RunBank(const Args& args) {
  const BankTimes times = LaunchBankBench(args.repeats);
  std::cout << std::setprecision(9);
  std::cout << "bank conflict_ms=" << times.conflict_ms
            << " padded_ms=" << times.padded_ms << " ok=" << (times.ok ? 1 : 0)
            << '\n';
  if (!args.csv.empty()) {
    std::ofstream out(args.csv, std::ios::app);
    if (!out) {
      Fail(1, "не удалось открыть CSV: " + args.csv);
    }
    out.imbue(std::locale::classic());
    out << std::setprecision(9);
    const int bad = times.ok ? 0 : 1;
    out << "bank,conflict,0,0,0,32,0,0," << times.conflict_ms << ",0,0,0,0,0,"
        << bad << ",0\n";
    out << "bank,padded,0,0,0,33,0,0," << times.padded_ms << ",0,0,0,0,0,"
        << bad << ",0\n";
  }
  if (!times.ok) {
    Fail(1, "тест банков дал неверный результат");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::cout.imbue(std::locale::classic());
  std::cerr.imbue(std::locale::classic());
  const Args args = ParseArgs(argc, argv);
  HostData data = Load(args);
  Timings timings;
  Run(args, data, timings);
  WriteOutput(args.output, data);
  if (!args.csv.empty()) {
    WriteCsv(args.csv, args, data, timings);
  }
  if (args.bank_bench) {
    RunBank(args);
  }
  if (timings.checked && !timings.ok) {
    Fail(1, "результат выходит за допуск");
  }
  return 0;
}
