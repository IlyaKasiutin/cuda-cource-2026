#include <thrust/device_vector.h>
#include <thrust/scan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "device_buffer.h"
#include "io.h"
#include "kernels.h"
#include "net.h"
#include "run.h"

namespace {

constexpr float kFdEps = 1e-3f;

bool Close(float got, float ref, float atol, float rtol) {
  return std::fabs(got - ref) <= atol + rtol * std::fabs(ref);
}

float MaxAbs(const std::vector<float>& left, const std::vector<float>& right) {
  float diff = 0.f;
  for (std::size_t i = 0; i < left.size(); ++i) {
    diff = std::max(diff, std::fabs(left[i] - right[i]));
  }
  return diff;
}

void GatherBatch(const CifarSet& data, const std::vector<int>& index, int start,
                 int count, std::vector<unsigned char>& images,
                 std::vector<int>& labels) {
  images.resize(static_cast<std::size_t>(count) * Net::kPix);
  labels.resize(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int id = index[static_cast<std::size_t>(start + i)];
    labels[static_cast<std::size_t>(i)] =
        data.labels[static_cast<std::size_t>(id)];
    const unsigned char* src =
        data.images.data() + static_cast<std::size_t>(id) * Net::kPix;
    unsigned char* dst =
        images.data() + static_cast<std::size_t>(i) * Net::kPix;
    for (int p = 0; p < Net::kPix; ++p) {
      dst[p] = src[p];
    }
  }
}

float EpochLr(float lr, int epoch, int epochs) {
  if (epochs < 2) {
    return lr;
  }
  if (epoch > (epochs * 3) / 4) {
    return lr * 0.01f;
  }
  if (epoch > epochs / 2) {
    return lr * 0.1f;
  }
  return lr;
}

int TrainEpochs(int n, int batch, int epochs) {
  constexpr int kDefaultEpochs = 20;
  constexpr int kMinUpdates = 1000;
  if (epochs != kDefaultEpochs) {
    return epochs;
  }
  const int batches = (n + batch - 1) / batch;
  const int need = (kMinUpdates + batches - 1) / batches;
  if (epochs < need) {
    return need;
  }
  return epochs;
}

void LearnBatch(Net& net, float lr) {
  net.Forward();
  net.LossAccum();
  net.Backward();
  net.Sgd(lr);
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

std::vector<int> CpuExclusive(const std::vector<int>& mask) {
  std::vector<int> scan(mask.size(), 0);
  int prefix = 0;
  for (std::size_t i = 0; i < mask.size(); ++i) {
    scan[i] = prefix;
    prefix += mask[i];
  }
  return scan;
}

std::vector<int> CpuCompact(const std::vector<int>& mask) {
  std::vector<int> out;
  for (std::size_t i = 0; i < mask.size(); ++i) {
    if (mask[i] != 0) {
      out.push_back(static_cast<int>(i));
    }
  }
  return out;
}

bool CheckScanCase(std::ostream& out, const std::string& name,
                   const std::vector<int>& mask) {
  const int n = static_cast<int>(mask.size());
  std::vector<int> got_scan(mask.size(), 0);
  std::vector<int> got_idx;
  if (n > 0) {
    DeviceBuffer<int> d_mask(static_cast<std::size_t>(n));
    DeviceBuffer<int> d_scan(static_cast<std::size_t>(n));
    CUDA_CHECK(cudaMemcpy(d_mask.data, mask.data(),
                          static_cast<std::size_t>(n) * sizeof(int),
                          cudaMemcpyHostToDevice));
    LaunchExclusiveScan(d_mask.data, d_scan.data, n);
    CUDA_CHECK(cudaMemcpy(got_scan.data(), d_scan.data,
                          static_cast<std::size_t>(n) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    DeviceBuffer<int> d_idx(static_cast<std::size_t>(n));
    const int got_n = CompactFromMask(d_mask.data, d_idx.data, n);
    got_idx.resize(static_cast<std::size_t>(got_n));
    if (got_n > 0) {
      CUDA_CHECK(cudaMemcpy(got_idx.data(), d_idx.data,
                            static_cast<std::size_t>(got_n) * sizeof(int),
                            cudaMemcpyDeviceToHost));
    }
  } else {
    const int got_n = CompactFromMask(nullptr, nullptr, 0);
    const bool ok = got_n == 0;
    out << "scan " << name << " n=0 compact=" << got_n
        << (ok ? " ok\n" : " FAIL\n");
    return ok;
  }
  const std::vector<int> ref_scan = CpuExclusive(mask);
  const std::vector<int> ref_idx = CpuCompact(mask);
  thrust::device_vector<int> t_mask(mask.begin(), mask.end());
  thrust::device_vector<int> t_scan(mask.size());
  thrust::exclusive_scan(t_mask.begin(), t_mask.end(), t_scan.begin());
  std::vector<int> thrust_scan(mask.size());
  thrust::copy(t_scan.begin(), t_scan.end(), thrust_scan.begin());
  const bool scan_ok = got_scan == ref_scan && got_scan == thrust_scan;
  const bool compact_ok = got_idx == ref_idx;
  const bool ok = scan_ok && compact_ok;
  out << "scan " << name << " n=" << n << " compact=" << got_idx.size()
      << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

void FillMask(std::vector<int>& mask, int mode, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> bit(0, 1);
  for (std::size_t i = 0; i < mask.size(); ++i) {
    if (mode == 0) {
      mask[i] = 0;
    } else if (mode == 1) {
      mask[i] = 1;
    } else {
      mask[i] = bit(rng);
    }
  }
}

bool CheckScan(std::ostream& out) {
  bool ok = CheckScanCase(out, "empty", {});
  std::vector<int> none(10, 0);
  std::vector<int> all(10, 1);
  std::vector<int> partial(300, 0);
  std::vector<int> wide(1000, 0);
  std::vector<int> random(777, 0);
  FillMask(partial, 2, 1);
  FillMask(wide, 2, 2);
  FillMask(random, 2, 3);
  ok = CheckScanCase(out, "none", none) && ok;
  ok = CheckScanCase(out, "all", all) && ok;
  ok = CheckScanCase(out, "partial300", partial) && ok;
  ok = CheckScanCase(out, "wide1000", wide) && ok;
  ok = CheckScanCase(out, "random777", random) && ok;
  return ok;
}

void CpuLayerNorm(const std::vector<float>& x, const std::vector<float>& gamma,
                  const std::vector<float>& beta, int rows, int cols, float eps,
                  std::vector<float>& y) {
  y.assign(x.size(), 0.f);
  for (int r = 0; r < rows; ++r) {
    float mu = 0.f;
    for (int j = 0; j < cols; ++j) {
      mu += x[static_cast<std::size_t>(r * cols + j)];
    }
    mu /= static_cast<float>(cols);
    float var = 0.f;
    for (int j = 0; j < cols; ++j) {
      const float d = x[static_cast<std::size_t>(r * cols + j)] - mu;
      var += d * d;
    }
    var /= static_cast<float>(cols);
    const float inv = 1.f / std::sqrt(var + eps);
    for (int j = 0; j < cols; ++j) {
      const float hat = (x[static_cast<std::size_t>(r * cols + j)] - mu) * inv;
      y[static_cast<std::size_t>(r * cols + j)] =
          gamma[static_cast<std::size_t>(j)] * hat +
          beta[static_cast<std::size_t>(j)];
    }
  }
}

bool CheckLayerNorm(std::ostream& out) {
  constexpr int rows = 4;
  constexpr int cols = 8;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> x(static_cast<std::size_t>(rows * cols));
  std::vector<float> gamma(static_cast<std::size_t>(cols), 1.f);
  std::vector<float> beta(static_cast<std::size_t>(cols), 0.f);
  for (float& v : x) {
    v = dist(rng);
  }
  DeviceBuffer<float> d_x(x.size());
  DeviceBuffer<float> d_g(gamma.size());
  DeviceBuffer<float> d_b(beta.size());
  DeviceBuffer<float> d_y(x.size());
  DeviceBuffer<float> d_mean(rows);
  DeviceBuffer<float> d_inv(rows);
  DeviceBuffer<float> d_hat(x.size());
  CUDA_CHECK(cudaMemcpy(d_x.data, x.data(), x.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_g.data, gamma.data(), gamma.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b.data, beta.data(), beta.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  LaunchLayerNorm(d_x.data, d_g.data, d_b.data, d_y.data, d_mean.data,
                  d_inv.data, d_hat.data, rows, cols, Net::kLnEps);
  std::vector<float> got(x.size());
  CUDA_CHECK(cudaMemcpy(got.data(), d_y.data, got.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::vector<float> ref;
  CpuLayerNorm(x, gamma, beta, rows, cols, Net::kLnEps, ref);
  const float diff = MaxAbs(got, ref);
  const bool ok = diff <= 1e-5f;
  out << "layernorm max_abs=" << diff << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

float CpuCe(const std::vector<float>& logits, const std::vector<int>& labels,
            int rows, int cols) {
  float sum = 0.f;
  for (int r = 0; r < rows; ++r) {
    float maxv = logits[static_cast<std::size_t>(r * cols)];
    for (int j = 1; j < cols; ++j) {
      maxv = std::max(maxv, logits[static_cast<std::size_t>(r * cols + j)]);
    }
    float se = 0.f;
    for (int j = 0; j < cols; ++j) {
      se += std::exp(logits[static_cast<std::size_t>(r * cols + j)] - maxv);
    }
    const int y = labels[static_cast<std::size_t>(r)];
    sum +=
        -(logits[static_cast<std::size_t>(r * cols + y)] - maxv - std::log(se));
  }
  return sum / static_cast<float>(rows);
}

bool CheckSoftmax(std::ostream& out) {
  constexpr int rows = 3;
  constexpr int cols = 5;
  std::vector<float> logits = {2.f, 0.5f, -1.f, 0.f, 1.f,  8.f,  8.f, 7.f,
                               0.f, 1.f,  -3.f, 4.f, 0.2f, 0.1f, 0.f};
  std::vector<int> labels = {0, 1, 3};
  DeviceBuffer<float> d_z(logits.size());
  DeviceBuffer<int> d_y(labels.size());
  DeviceBuffer<float> d_loss(rows);
  DeviceBuffer<float> d_dz(logits.size());
  DeviceBuffer<float> d_sum(1);
  DeviceBuffer<float> d_partial(256);
  CUDA_CHECK(cudaMemcpy(d_z.data, logits.data(), logits.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y.data, labels.data(), labels.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  LaunchSoftmaxCe(d_z.data, d_y.data, d_loss.data, d_dz.data, rows, cols,
                  1.f / rows);
  LaunchReduceSum(d_loss.data, d_partial.data, d_sum.data, rows, 1.f / rows);
  float got = 0.f;
  CUDA_CHECK(
      cudaMemcpy(&got, d_sum.data, sizeof(float), cudaMemcpyDeviceToHost));
  const float ref = CpuCe(logits, labels, rows, cols);
  const bool ok = Close(got, ref, 1e-5f, 1e-5f);
  out << "softmax_ce ours=" << got << " ref=" << ref
      << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

CifarSet MakeTiny(int n, unsigned seed) {
  CifarSet data;
  data.n = n;
  data.images.resize(static_cast<std::size_t>(n) * Net::kPix);
  data.labels.resize(static_cast<std::size_t>(n));
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> pix(0, 255);
  std::uniform_int_distribution<int> cls(0, 99);
  for (int i = 0; i < n; ++i) {
    data.labels[static_cast<std::size_t>(i)] = cls(rng);
    for (int p = 0; p < Net::kPix; ++p) {
      data.images[static_cast<std::size_t>(i) * Net::kPix + p] =
          static_cast<unsigned char>(pix(rng));
    }
  }
  return data;
}

float LossWithWeights(Net& net, const CifarSet& data,
                      const std::vector<float>& weights) {
  net.CopyWeightsFrom(weights);
  net.UploadBatch(data.images.data(), data.labels.data(), data.n);
  net.Forward();
  net.Loss();
  return net.ReadLoss();
}

bool CheckFinite(std::ostream& out) {
  const CifarSet data = MakeTiny(2, 11);
  std::vector<float> weights;
  InitWeights(weights, 42);
  float mean[3];
  float stdev[3];
  ComputeNorm(data, mean, stdev);
  Net net(2);
  net.SetNorm(mean, stdev);
  net.CopyWeightsFrom(weights);
  net.UploadBatch(data.images.data(), data.labels.data(), data.n);
  net.Forward();
  net.Loss();
  net.Backward();
  std::vector<float> grads;
  net.CopyGradsTo(grads);
  const int ids[4] = {ParamOffsetGamma(), ParamOffsetGamma() + 3,
                      ParamOffsetF3W(), ParamOffsetC1W()};
  bool ok = true;
  float max_abs = 0.f;
  for (int id : ids) {
    std::vector<float> plus = weights;
    std::vector<float> minus = weights;
    plus[static_cast<std::size_t>(id)] += kFdEps;
    minus[static_cast<std::size_t>(id)] -= kFdEps;
    const float lp = LossWithWeights(net, data, plus);
    const float lm = LossWithWeights(net, data, minus);
    const float numeric = (lp - lm) / (2.f * kFdEps);
    const float analytic = grads[static_cast<std::size_t>(id)];
    const float diff = std::fabs(numeric - analytic);
    max_abs = std::max(max_abs, diff);
    ok = Close(numeric, analytic, 2e-2f, 5e-2f) && ok;
    out << "finite id=" << id << " numeric=" << numeric
        << " backprop=" << analytic << " abs=" << diff << '\n';
  }
  out << "finite eps=" << kFdEps << " max_abs=" << max_abs
      << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

void WriteBin(std::ostream& out, const std::vector<float>& values) {
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void WriteStepDump(const std::string& path) {
  const CifarSet data = MakeTiny(2, 11);
  std::vector<float> weights;
  InitWeights(weights, 42);
  float mean[3];
  float stdev[3];
  ComputeNorm(data, mean, stdev);
  Net net(2);
  net.SetNorm(mean, stdev);
  net.CopyWeightsFrom(weights);
  net.UploadBatch(data.images.data(), data.labels.data(), data.n);
  net.Forward();
  std::vector<float> input(static_cast<std::size_t>(2 * Net::kPix));
  std::vector<float> fc1(static_cast<std::size_t>(2 * Net::kHidden1));
  std::vector<float> ln(static_cast<std::size_t>(2 * Net::kHidden1));
  std::vector<float> logits(static_cast<std::size_t>(2 * Net::kClasses));
  net.DownloadInput(input.data());
  net.DownloadFc1(fc1.data());
  net.DownloadLn(ln.data());
  net.DownloadLogits(logits.data());
  net.Loss();
  const float loss = net.ReadLoss();
  net.Backward();
  std::vector<float> grads;
  net.CopyGradsTo(grads);
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    Fail(1, "не удалось записать дамп шага");
  }
  const int n = 2;
  out.write(reinterpret_cast<const char*>(&n), sizeof(int));
  out.write(reinterpret_cast<const char*>(mean), 3 * sizeof(float));
  out.write(reinterpret_cast<const char*>(stdev), 3 * sizeof(float));
  out.write(reinterpret_cast<const char*>(data.labels.data()), 2 * sizeof(int));
  WriteBin(out, input);
  WriteBin(out, weights);
  WriteBin(out, fc1);
  WriteBin(out, ln);
  WriteBin(out, logits);
  out.write(reinterpret_cast<const char*>(&loss), sizeof(float));
  WriteBin(out, grads);
}

float TimeStep(Net& net, const CifarSet& data, int batch, bool naive,
               int steps) {
  std::vector<int> index(static_cast<std::size_t>(data.n));
  std::iota(index.begin(), index.end(), 0);
  std::vector<unsigned char> images;
  std::vector<int> labels;
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int s = 0; s < steps; ++s) {
    if (naive) {
      net.RecreateWorkspace();
    }
    GatherBatch(data, index, 0, batch, images, labels);
    net.UploadBatch(images.data(), labels.data(), batch);
    LearnBatch(net, 0.01f);
    if (naive) {
      (void)net.ReadLoss();
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto t1 = std::chrono::steady_clock::now();
  const float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
  return ms / static_cast<float>(steps);
}

}  // namespace

void RunTrain(const Args& args) {
  RejectOutputConflict(args.output, args.input);
  const CifarSet data = ReadCifar(args.input);
  Checkpoint ckpt;
  ComputeNorm(data, ckpt.mean, ckpt.stdev);
  InitWeights(ckpt.weights, static_cast<unsigned>(args.seed));
  Net net(args.batch);
  net.SetNorm(ckpt.mean, ckpt.stdev);
  net.CopyWeightsFrom(ckpt.weights);
  std::mt19937 rng(static_cast<unsigned>(args.seed));
  std::vector<int> index(static_cast<std::size_t>(data.n));
  std::iota(index.begin(), index.end(), 0);
  std::vector<unsigned char> images;
  std::vector<int> labels;
  const int epochs = TrainEpochs(data.n, args.batch, args.epochs);
  std::cout << "examples " << data.n << " batch " << args.batch << " epochs "
            << epochs << " lr " << args.lr << " seed " << args.seed << '\n';
  const auto t0 = std::chrono::steady_clock::now();
  for (int epoch = 1; epoch <= epochs; ++epoch) {
    std::shuffle(index.begin(), index.end(), rng);
    const float lr = EpochLr(args.lr, epoch, epochs);
    net.ZeroEpochLoss();
    for (int start = 0; start < data.n; start += args.batch) {
      const int count = std::min(args.batch, data.n - start);
      GatherBatch(data, index, start, count, images, labels);
      net.UploadBatch(images.data(), labels.data(), count);
      LearnBatch(net, lr);
    }
    const float train_loss = net.ReadEpochLoss() / static_cast<float>(data.n);
    std::cout << "epoch " << epoch << " lr " << lr << " train_loss "
              << train_loss << '\n';
  }
  const auto t1 = std::chrono::steady_clock::now();
  net.CopyWeightsTo(ckpt.weights);
  SaveCheckpoint(args.output, ckpt);
  const float sec = std::chrono::duration<float>(t1 - t0).count();
  std::cout << "checkpoint " << args.output << " train_sec " << sec << '\n';
}

void RunEval(const Args& args) {
  const std::string ckpt_path = CheckpointBeside(args.input);
  RejectOutputConflict(args.output, args.input);
  RejectOutputConflict(args.output, ckpt_path);
  const CifarSet data = ReadCifar(args.input);
  const Checkpoint ckpt = LoadCheckpoint(ckpt_path);
  const int batch = std::min(args.batch, data.n);
  Net net(batch);
  net.SetNorm(ckpt.mean, ckpt.stdev);
  net.CopyWeightsFrom(ckpt.weights);
  std::vector<int> pred(static_cast<std::size_t>(data.n));
  std::vector<int> index(static_cast<std::size_t>(data.n));
  std::iota(index.begin(), index.end(), 0);
  std::vector<unsigned char> images;
  std::vector<int> labels;
  for (int start = 0; start < data.n; start += batch) {
    const int count = std::min(batch, data.n - start);
    GatherBatch(data, index, start, count, images, labels);
    net.UploadBatch(images.data(), labels.data(), count);
    net.Forward();
    net.DownloadPred(pred.data() + start);
  }
  WritePreds(args.output, pred);
  DeviceBuffer<int> d_pred(static_cast<std::size_t>(data.n));
  DeviceBuffer<int> d_lab(static_cast<std::size_t>(data.n));
  DeviceBuffer<int> d_mask(static_cast<std::size_t>(data.n));
  DeviceBuffer<int> d_idx(static_cast<std::size_t>(data.n));
  CUDA_CHECK(cudaMemcpy(d_pred.data, pred.data(),
                        static_cast<std::size_t>(data.n) * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_lab.data, data.labels.data(),
                        static_cast<std::size_t>(data.n) * sizeof(int),
                        cudaMemcpyHostToDevice));
  LaunchErrorMask(d_pred.data, d_lab.data, d_mask.data, data.n);
  const int errors = CompactFromMask(d_mask.data, d_idx.data, data.n);
  const float acc =
      1.f - static_cast<float>(errors) / static_cast<float>(data.n);
  std::cout << "accuracy " << acc << " errors " << errors << '\n';
}

void RunCheck(const Args& args) {
  std::ostringstream report;
  report << std::setprecision(8);
  const bool ln_ok = CheckLayerNorm(report);
  const bool ce_ok = CheckSoftmax(report);
  const bool scan_ok = CheckScan(report);
  const bool fd_ok = CheckFinite(report);
  WriteStepDump(args.output + ".step");
  report << "step_dump " << args.output << ".step\n";
  const std::string text = report.str();
  WriteText(args.output, text);
  std::cout << text;
  if (!ln_ok || !ce_ok || !scan_ok || !fd_ok) {
    Fail(1, "проверка не сошлась");
  }
}

void RunBench(const Args& args) {
  const CifarSet data = MakeTiny(128, 42);
  std::vector<float> weights;
  InitWeights(weights, 42);
  float mean[3];
  float stdev[3];
  ComputeNorm(data, mean, stdev);
  Net net(64);
  net.SetNorm(mean, stdev);
  net.CopyWeightsFrom(weights);
  for (int i = 0; i < 5; ++i) {
    net.UploadBatch(data.images.data(), data.labels.data(), 64);
    LearnBatch(net, 0.01f);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const float reuse = TimeStep(net, data, 64, false, args.repeats);
  const float naive = TimeStep(net, data, 64, true, args.repeats);
  std::vector<int> mask(10000, 0);
  FillMask(mask, 2, 5);
  DeviceBuffer<int> d_mask(mask.size());
  DeviceBuffer<int> d_idx(mask.size());
  CUDA_CHECK(cudaMemcpy(d_mask.data, mask.data(), mask.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  int errors = 0;
  for (int i = 0; i < args.repeats; ++i) {
    errors = CompactFromMask(d_mask.data, d_idx.data, 10000);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto t1 = std::chrono::steady_clock::now();
  const float scan_ms =
      std::chrono::duration<float, std::milli>(t1 - t0).count() /
      static_cast<float>(args.repeats);
  std::ostringstream report;
  report << std::setprecision(6);
  report << "reuse_ms " << reuse << '\n';
  report << "naive_ms " << naive << '\n';
  report << "scan_ms " << scan_ms << " errors " << errors << '\n';
  const std::string text = report.str();
  WriteText(args.output, text);
  std::cout << text;
}
