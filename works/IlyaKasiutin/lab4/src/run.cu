#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "cuda_check.h"
#include "io.h"
#include "kernels.h"
#include "net.h"
#include "run.h"

namespace {

struct Pair {
  std::vector<float> x;
  std::vector<float> y;
};

struct PhaseMs {
  float h2d = 0.f;
  float forward = 0.f;
  float loss = 0.f;
  float backward = 0.f;
  float update = 0.f;
};

constexpr int kStepsPerGroup = 20;
constexpr float kEps = 1e-3f;

Pair MakeSine(int n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-3.14159265f, 3.14159265f);
  Pair data;
  data.x.resize(static_cast<std::size_t>(n));
  data.y.resize(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const std::size_t index = static_cast<std::size_t>(i);
    data.x[index] = dist(rng);
    data.y[index] = std::sin(data.x[index]);
  }
  return data;
}

float Median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  const std::size_t n = values.size();
  if (n % 2 == 1) {
    return values[n / 2];
  }
  return 0.5f * (values[n / 2 - 1] + values[n / 2]);
}

bool Close(float got, float ref, float atol, float rtol) {
  return std::fabs(got - ref) <= atol + rtol * std::fabs(ref);
}

void PackBatch(const Dataset& data, const std::vector<int>& index, int start,
               int count, std::vector<float>& x, std::vector<float>& y) {
  x.resize(static_cast<std::size_t>(count));
  y.resize(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int id = index[static_cast<std::size_t>(start + i)];
    x[static_cast<std::size_t>(i)] = data.x[static_cast<std::size_t>(id)];
    y[static_cast<std::size_t>(i)] = data.y[static_cast<std::size_t>(id)];
  }
}

void LearnBatch(Net& net, const float* x, const float* y, int n, float lr) {
  net.Upload(x, y, n);
  net.Forward();
  net.Loss();
  net.AccumulateSquares();
  net.BackwardGrads();
  net.Sgd(lr);
}

float TrainEpoch(Net& net, const Dataset& data, std::vector<int>& index,
                 std::mt19937& rng, float lr, int batch, bool read_loss) {
  std::shuffle(index.begin(), index.end(), rng);
  net.ZeroEpochSum();
  std::vector<float> x;
  std::vector<float> y;
  const int n = static_cast<int>(data.x.size());
  for (int start = 0; start < n; start += batch) {
    const int count = std::min(batch, n - start);
    PackBatch(data, index, start, count, x, y);
    LearnBatch(net, x.data(), y.data(), count, lr);
  }
  if (!read_loss) {
    return 0.f;
  }
  return net.ReadEpochSum() / static_cast<float>(n);
}

void PredictRange(Net& net, const std::vector<float>& x, int start, int count,
                  float* dest) {
  net.Upload(x.data() + start, nullptr, count);
  net.Forward();
  net.DownloadPred(dest);
}

float ReduceOnDevice(const std::vector<float>& values) {
  const int n = static_cast<int>(values.size());
  float* in = nullptr;
  float* partial = nullptr;
  float* out = nullptr;
  CheckCuda(cudaMalloc(&in, static_cast<std::size_t>(n) * sizeof(float)));
  CheckCuda(cudaMalloc(&partial, 256 * sizeof(float)));
  CheckCuda(cudaMalloc(&out, sizeof(float)));
  CheckCuda(cudaMemcpy(in, values.data(),
                       static_cast<std::size_t>(n) * sizeof(float),
                       cudaMemcpyHostToDevice));
  LaunchReduceSum(in, partial, out, n, 1.f);
  float sum = 0.f;
  CheckCuda(cudaMemcpy(&sum, out, sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(out);
  cudaFree(partial);
  cudaFree(in);
  return sum;
}

float ReduceThrust(const std::vector<float>& values) {
  thrust::device_vector<float> device(values.begin(), values.end());
  return thrust::reduce(device.begin(), device.end(), 0.f,
                        thrust::plus<float>());
}

bool CheckCase(std::ostream& out, const std::string& name,
               const std::vector<float>& values) {
  const float ours = ReduceOnDevice(values);
  const float ref = ReduceThrust(values);
  const float diff = std::fabs(ours - ref);
  const bool ok = Close(ours, ref, 1e-4f, 1e-4f);
  out << name << " n=" << values.size() << " ours=" << ours << " thrust=" << ref
      << " abs=" << diff << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

std::vector<float> Range(int n, float scale) {
  std::vector<float> values(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    values[static_cast<std::size_t>(i)] = scale * static_cast<float>(i);
  }
  return values;
}

bool CheckReduce(std::ostream& out) {
  bool ok = CheckCase(out, "one", {1.5f});
  ok = CheckCase(out, "partial_block", Range(100, 0.01f)) && ok;
  ok = CheckCase(out, "multi_block", Range(10000, 0.001f)) && ok;
  Pair random = MakeSine(4096, 42);
  ok = CheckCase(out, "random", random.x) && ok;
  return ok;
}

float SumSquares(Net& net, const std::vector<float>& weights,
                 const std::vector<float>& x, const std::vector<float>& y) {
  net.CopyWeightsFrom(weights);
  net.Upload(x.data(), y.data(), static_cast<int>(x.size()));
  net.Forward();
  net.Loss();
  return net.ReadLossSum();
}

float SliceSum(Net& net, const std::vector<float>& weights, const Pair& data,
               int start, int count) {
  const std::vector<float> x(data.x.begin() + start,
                             data.x.begin() + start + count);
  const std::vector<float> y(data.y.begin() + start,
                             data.y.begin() + start + count);
  return SumSquares(net, weights, x, y);
}

bool CheckPartial(std::ostream& out) {
  constexpr int n = 100;
  constexpr int batch = 64;
  const Pair data = MakeSine(n, 1);
  std::vector<float> weights;
  InitWeights(weights, 42);
  Net net(n);
  const float full = SumSquares(net, weights, data.x, data.y);
  const float parts = SliceSum(net, weights, data, 0, batch) +
                      SliceSum(net, weights, data, batch, n - batch);
  const float diff = std::fabs(full - parts);
  const bool ok = Close(parts, full, 1e-4f, 1e-4f);
  out << "partial_batch full=" << full << " parts=" << parts << " abs=" << diff
      << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

float NumericGrad(Net& net, std::vector<float> weights, const Pair& data,
                  int index) {
  weights[static_cast<std::size_t>(index)] += kEps;
  const float plus = SumSquares(net, weights, data.x, data.y);
  weights[static_cast<std::size_t>(index)] -= 2.f * kEps;
  const float minus = SumSquares(net, weights, data.x, data.y);
  const float n = static_cast<float>(data.x.size());
  return (plus - minus) / (2.f * kEps * n);
}

bool CheckGrad(std::ostream& out) {
  const Pair data = MakeSine(7, 7);
  std::vector<float> weights;
  InitWeights(weights, 42);
  Net net(static_cast<int>(data.x.size()));
  net.CopyWeightsFrom(weights);
  net.Upload(data.x.data(), data.y.data(), static_cast<int>(data.x.size()));
  net.Forward();
  net.Loss();
  net.BackwardGrads();
  std::vector<float> grads;
  net.CopyGradsTo(grads);
  float max_abs = 0.f;
  float max_grad = 0.f;
  bool ok = true;
  for (int i = 0; i < Net::kHidden; ++i) {
    const float numeric = NumericGrad(net, weights, data, i);
    const float analytic = grads[static_cast<std::size_t>(i)];
    const float diff = std::fabs(numeric - analytic);
    max_abs = std::max(max_abs, diff);
    max_grad = std::max(max_grad, std::fabs(analytic));
    ok = Close(numeric, analytic, 1e-3f, 1e-2f) && ok;
    out << "finite w1[" << i << "] numeric=" << numeric
        << " backprop=" << analytic << " abs=" << diff << '\n';
  }
  ok = ok && max_grad > 1e-5f;
  out << "finite eps=" << kEps << " atol=1e-3 rtol=1e-2 max_abs=" << max_abs
      << " max_hidden_grad=" << max_grad << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

void WriteVector(std::ostream& out, const std::string& key,
                 const std::vector<float>& values) {
  out << key << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (float value : values) {
    out << ' ' << value;
  }
  out << '\n';
}

void WriteStep(std::ostream& out) {
  constexpr int n = 7;
  constexpr float lr = 0.05f;
  const Pair data = MakeSine(n, 7);
  std::vector<float> weights;
  InitWeights(weights, 42);
  Net net(n);
  net.CopyWeightsFrom(weights);
  net.Upload(data.x.data(), data.y.data(), n);
  net.Forward();
  std::vector<float> pred(static_cast<std::size_t>(n));
  net.DownloadPred(pred.data());
  net.Loss();
  const float loss = net.ReadLossSum() / static_cast<float>(n);
  net.BackwardGrads();
  std::vector<float> grads;
  net.CopyGradsTo(grads);
  net.Sgd(lr);
  std::vector<float> after;
  net.CopyWeightsTo(after);
  out << "step_n " << n << '\n';
  out << "step_lr " << lr << '\n';
  WriteVector(out, "step_x", data.x);
  WriteVector(out, "step_y", data.y);
  WriteVector(out, "step_w", weights);
  WriteVector(out, "step_pred", pred);
  out << "step_loss " << loss << '\n';
  WriteVector(out, "step_grad", grads);
  WriteVector(out, "step_w_after", after);
}

void WriteText(const std::string& path, const std::string& text) {
  std::ofstream out(path);
  if (!out) {
    Fail(1, "не удалось записать результат: " + path);
  }
  out << text;
  if (!out) {
    Fail(1, "не удалось записать результат: " + path);
  }
}

void Warmup(Net& net, const Pair& data, float lr) {
  for (int i = 0; i < 10; ++i) {
    net.Upload(data.x.data(), data.y.data(), static_cast<int>(data.x.size()));
    net.Forward();
    net.Loss();
    net.BackwardGrads();
    net.Sgd(lr);
  }
  CheckCuda(cudaDeviceSynchronize());
}

float TimeGroup(Net& net, const Pair& data, float lr, bool naive,
                bool sync_loss) {
  const auto t0 = std::chrono::steady_clock::now();
  const int n = static_cast<int>(data.x.size());
  for (int step = 0; step < kStepsPerGroup; ++step) {
    if (naive) {
      net.RecreateWorkspace();
    }
    net.Upload(data.x.data(), data.y.data(), n);
    net.Forward();
    net.Loss();
    net.BackwardGrads();
    net.Sgd(lr);
    if (sync_loss) {
      (void)net.ReadLossSum();
    }
  }
  if (!sync_loss) {
    CheckCuda(cudaDeviceSynchronize());
  }
  const auto t1 = std::chrono::steady_clock::now();
  const float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
  return ms / static_cast<float>(kStepsPerGroup);
}

float MedianStep(int batch, bool naive, bool sync_loss, int groups, float lr) {
  const Pair data = MakeSine(batch, 42);
  std::vector<float> weights;
  InitWeights(weights, 42);
  Net net(batch);
  net.CopyWeightsFrom(weights);
  Warmup(net, data, lr);
  std::vector<float> samples(static_cast<std::size_t>(groups));
  for (float& sample : samples) {
    sample = TimeGroup(net, data, lr, naive, sync_loss);
  }
  return Median(std::move(samples));
}

float EventMs(cudaEvent_t start, cudaEvent_t stop) {
  CheckCuda(cudaEventSynchronize(stop));
  float ms = 0.f;
  CheckCuda(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}

PhaseMs OnePhase(Net& net, const Pair& data, float lr, cudaEvent_t* ev) {
  const int n = static_cast<int>(data.x.size());
  CheckCuda(cudaEventRecord(ev[0]));
  net.Upload(data.x.data(), data.y.data(), n);
  CheckCuda(cudaEventRecord(ev[1]));
  net.Forward();
  CheckCuda(cudaEventRecord(ev[2]));
  net.Loss();
  CheckCuda(cudaEventRecord(ev[3]));
  net.BackwardGrads();
  CheckCuda(cudaEventRecord(ev[4]));
  net.Sgd(lr);
  CheckCuda(cudaEventRecord(ev[5]));
  PhaseMs phase;
  phase.h2d = EventMs(ev[0], ev[1]);
  phase.forward = EventMs(ev[1], ev[2]);
  phase.loss = EventMs(ev[2], ev[3]);
  phase.backward = EventMs(ev[3], ev[4]);
  phase.update = EventMs(ev[4], ev[5]);
  return phase;
}

PhaseMs MedianPhase(const std::vector<PhaseMs>& samples) {
  std::vector<float> h2d;
  std::vector<float> forward;
  std::vector<float> loss;
  std::vector<float> backward;
  std::vector<float> update;
  for (const PhaseMs& sample : samples) {
    h2d.push_back(sample.h2d);
    forward.push_back(sample.forward);
    loss.push_back(sample.loss);
    backward.push_back(sample.backward);
    update.push_back(sample.update);
  }
  PhaseMs out;
  out.h2d = Median(std::move(h2d));
  out.forward = Median(std::move(forward));
  out.loss = Median(std::move(loss));
  out.backward = Median(std::move(backward));
  out.update = Median(std::move(update));
  return out;
}

PhaseMs MeasurePhase(int batch, int repeats, float lr) {
  const Pair data = MakeSine(batch, 42);
  std::vector<float> weights;
  InitWeights(weights, 42);
  Net net(batch);
  net.CopyWeightsFrom(weights);
  Warmup(net, data, lr);
  cudaEvent_t ev[6];
  for (cudaEvent_t& event : ev) {
    CheckCuda(cudaEventCreate(&event));
  }
  std::vector<PhaseMs> samples(static_cast<std::size_t>(repeats));
  for (PhaseMs& sample : samples) {
    sample = OnePhase(net, data, lr, ev);
  }
  for (cudaEvent_t event : ev) {
    cudaEventDestroy(event);
  }
  return MedianPhase(samples);
}

void AppendStep(std::ostream& out, const std::string& name, int batch,
                float step_ms) {
  out << name << " batch=" << batch << " step_ms=" << step_ms
      << " per_sample_us=" << (1000.f * step_ms / static_cast<float>(batch))
      << '\n';
}

void AppendPhase(std::ostream& out, const std::string& name, int batch,
                 const PhaseMs& phase) {
  out << name << " batch=" << batch << " h2d_ms=" << phase.h2d
      << " forward_ms=" << phase.forward << " loss_ms=" << phase.loss
      << " backward_ms=" << phase.backward << " update_ms=" << phase.update
      << '\n';
}

std::vector<float> WeightsAfterStep(bool naive, float lr) {
  const Pair data = MakeSine(32, 42);
  std::vector<float> weights;
  InitWeights(weights, 42);
  Net net(32);
  net.CopyWeightsFrom(weights);
  if (naive) {
    net.RecreateWorkspace();
  }
  net.Upload(data.x.data(), data.y.data(), 32);
  net.Forward();
  net.Loss();
  net.BackwardGrads();
  net.Sgd(lr);
  std::vector<float> after;
  net.CopyWeightsTo(after);
  return after;
}

float MaxAbsDiff(const std::vector<float>& left,
                 const std::vector<float>& right) {
  float diff = 0.f;
  for (std::size_t i = 0; i < left.size(); ++i) {
    diff = std::max(diff, std::fabs(left[i] - right[i]));
  }
  return diff;
}

}  // namespace

void RunTrain(const Args& args) {
  const Dataset data = ReadPairs(args.input);
  if (data.x.empty()) {
    Fail(2, "пустой обучающий файл");
  }
  std::vector<float> weights;
  InitWeights(weights, static_cast<unsigned>(args.seed));
  Net net(args.batch);
  net.CopyWeightsFrom(weights);
  std::mt19937 rng(static_cast<unsigned>(args.seed));
  std::vector<int> index(data.x.size());
  std::iota(index.begin(), index.end(), 0);
  std::cout << std::setprecision(8);
  std::cout << "examples " << data.x.size() << " batch " << args.batch
            << " epochs " << args.epochs << " lr " << args.lr << " seed "
            << args.seed << '\n';
  for (int epoch = 1; epoch <= args.epochs; ++epoch) {
    const bool log = epoch % 50 == 0 || epoch == args.epochs;
    const float mse =
        TrainEpoch(net, data, index, rng, args.lr, args.batch, log);
    if (log) {
      std::cout << "epoch " << epoch << " train_mse " << mse << '\n';
    }
  }
  net.CopyWeightsTo(weights);
  SaveCheckpoint(args.output, weights);
  std::cout << "checkpoint " << args.output << '\n';
}

void RunEval(const Args& args) {
  const std::vector<float> x = ReadValues(args.input);
  if (x.empty()) {
    Fail(2, "пустой файл входов");
  }
  const std::vector<float> weights =
      LoadCheckpoint(CheckpointBeside(args.input));
  constexpr int kBatch = 256;
  Net net(std::min(kBatch, static_cast<int>(x.size())));
  net.CopyWeightsFrom(weights);
  std::vector<float> pred(x.size());
  const int n = static_cast<int>(x.size());
  const int batch = std::min(kBatch, n);
  for (int start = 0; start < n; start += batch) {
    const int count = std::min(batch, n - start);
    PredictRange(net, x, start, count, pred.data() + start);
  }
  WriteValues(args.output, pred);
}

void RunCheck(const Args& args) {
  std::ostringstream report;
  report << std::setprecision(8);
  const bool reduce_ok = CheckReduce(report);
  const bool partial_ok = CheckPartial(report);
  const bool grad_ok = CheckGrad(report);
  WriteStep(report);
  const std::string text = report.str();
  WriteText(args.output, text);
  std::cout << text;
  if (!reduce_ok || !partial_ok || !grad_ok) {
    Fail(1, "проверка не сошлась");
  }
}

void RunBench(const Args& args) {
  const float naive = MedianStep(32, true, true, args.repeats, args.lr);
  const float reuse = MedianStep(32, false, false, args.repeats, args.lr);
  const float wide = MedianStep(256, false, false, args.repeats, args.lr);
  const PhaseMs phase32 = MeasurePhase(32, args.repeats, args.lr);
  const PhaseMs phase256 = MeasurePhase(256, args.repeats, args.lr);
  std::ostringstream report;
  report << std::setprecision(6);
  report << "warmup_steps 10 excluded\n";
  report << "groups " << args.repeats << " steps_per_group " << kStepsPerGroup
         << '\n';
  report << "naive: malloc workspace and D2H loss every step\n";
  report << "reuse: buffers stay, one sync per group, loss stays on GPU\n";
  AppendStep(report, "naive", 32, naive);
  AppendStep(report, "reuse", 32, reuse);
  AppendStep(report, "reuse", 256, wide);
  AppendPhase(report, "phase", 32, phase32);
  AppendPhase(report, "phase", 256, phase256);
  const float match = MaxAbsDiff(WeightsAfterStep(true, args.lr),
                                 WeightsAfterStep(false, args.lr));
  report << "naive_vs_reuse_max_abs " << match << '\n';
  const std::string text = report.str();
  WriteText(args.output, text);
  std::cout << text;
}
