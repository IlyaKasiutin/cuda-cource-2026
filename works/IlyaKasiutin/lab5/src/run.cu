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
    const int id = index[start + i];
    labels[i] = data.labels[id];
    const unsigned char* src = data.images.data() + id * Net::kPix;
    unsigned char* dst = images.data() + i * Net::kPix;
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

void FillRandom(std::vector<float>& values, std::mt19937& rng, float lo,
                float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& value : values) {
    value = dist(rng);
  }
}

void CpuLayerNorm(const std::vector<float>& x, const std::vector<float>& gamma,
                  const std::vector<float>& beta, int rows, int cols, float eps,
                  std::vector<float>& y, std::vector<float>& xhat,
                  std::vector<float>& inv_std) {
  y.assign(x.size(), 0.f);
  xhat.assign(x.size(), 0.f);
  inv_std.assign(static_cast<std::size_t>(rows), 0.f);
  for (int r = 0; r < rows; ++r) {
    float mu = 0.f;
    for (int j = 0; j < cols; ++j) {
      mu += x[r * cols + j];
    }
    mu /= static_cast<float>(cols);
    float var = 0.f;
    for (int j = 0; j < cols; ++j) {
      const float d = x[r * cols + j] - mu;
      var += d * d;
    }
    var /= static_cast<float>(cols);
    const float inv = 1.f / std::sqrt(var + eps);
    inv_std[r] = inv;
    for (int j = 0; j < cols; ++j) {
      const float hat = (x[r * cols + j] - mu) * inv;
      xhat[r * cols + j] = hat;
      y[r * cols + j] = gamma[j] * hat + beta[j];
    }
  }
}

void CpuLayerNormBackward(const std::vector<float>& dy,
                          const std::vector<float>& xhat,
                          const std::vector<float>& inv_std,
                          const std::vector<float>& gamma, int rows, int cols,
                          std::vector<float>& dx, std::vector<float>& dgamma,
                          std::vector<float>& dbeta) {
  dx.assign(dy.size(), 0.f);
  dgamma.assign(static_cast<std::size_t>(cols), 0.f);
  dbeta.assign(static_cast<std::size_t>(cols), 0.f);
  for (int r = 0; r < rows; ++r) {
    float sum_dxhat = 0.f;
    float sum_dxhat_xhat = 0.f;
    for (int j = 0; j < cols; ++j) {
      const int i = r * cols + j;
      const float dxhat = dy[i] * gamma[j];
      sum_dxhat += dxhat;
      sum_dxhat_xhat += dxhat * xhat[i];
      dgamma[j] += dy[i] * xhat[i];
      dbeta[j] += dy[i];
    }
    const float mean_dxhat = sum_dxhat / static_cast<float>(cols);
    const float mean_dxhat_xhat = sum_dxhat_xhat / static_cast<float>(cols);
    const float inv = inv_std[r];
    for (int j = 0; j < cols; ++j) {
      const int i = r * cols + j;
      const float dxhat = dy[i] * gamma[j];
      dx[i] = inv * (dxhat - mean_dxhat - xhat[i] * mean_dxhat_xhat);
    }
  }
}

bool CheckLayerNormBackward(
    std::ostream& out, const std::string& name, const std::vector<float>& dy,
    const std::vector<float>& gamma, const std::vector<float>& ref_hat,
    const std::vector<float>& ref_inv, const DeviceBuffer<float>& d_hat,
    const DeviceBuffer<float>& d_inv, const DeviceBuffer<float>& d_g, int rows,
    int cols) {
  DeviceBuffer<float> d_dy(dy.size());
  DeviceBuffer<float> d_dx(dy.size());
  DeviceBuffer<float> d_dg(gamma.size());
  DeviceBuffer<float> d_db(gamma.size());
  CUDA_CHECK(cudaMemcpy(d_dy.data, dy.data(), dy.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  LaunchLayerNormBackward(d_dy.data, d_hat.data, d_inv.data, d_g.data,
                          d_dx.data, rows, cols);
  LaunchLayerNormParamGrad(d_dy.data, d_hat.data, d_dg.data, d_db.data, rows,
                           cols);
  std::vector<float> got_dx(dy.size());
  std::vector<float> got_dg(gamma.size());
  std::vector<float> got_db(gamma.size());
  CUDA_CHECK(cudaMemcpy(got_dx.data(), d_dx.data, got_dx.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_dg.data(), d_dg.data, got_dg.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_db.data(), d_db.data, got_db.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::vector<float> ref_dx;
  std::vector<float> ref_dg;
  std::vector<float> ref_db;
  CpuLayerNormBackward(dy, ref_hat, ref_inv, gamma, rows, cols, ref_dx, ref_dg,
                       ref_db);
  const float dx = MaxAbs(got_dx, ref_dx);
  const float dg = MaxAbs(got_dg, ref_dg);
  const float db = MaxAbs(got_db, ref_db);
  const bool ok = dx <= 1e-5f && dg <= 1e-5f && db <= 1e-5f;
  out << "layernorm " << name << " backward dx=" << dx << " dgamma=" << dg
      << " dbeta=" << db << (ok ? " ok\n" : " FAIL\n");
  return ok;
}

bool CheckLayerNormCase(std::ostream& out, const std::string& name, int rows,
                        int cols, unsigned seed, bool check_backward) {
  std::mt19937 rng(seed);
  std::vector<float> x(rows * cols);
  std::vector<float> gamma(cols);
  std::vector<float> beta(cols);
  std::vector<float> dy(x.size());
  FillRandom(x, rng, -1.f, 1.f);
  if (check_backward) {
    FillRandom(gamma, rng, 0.5f, 1.5f);
    FillRandom(beta, rng, -0.25f, 0.25f);
    FillRandom(dy, rng, -1.f, 1.f);
  } else {
    gamma.assign(cols, 1.f);
    beta.assign(cols, 0.f);
  }
  DeviceBuffer<float> d_x(x.size());
  DeviceBuffer<float> d_g(gamma.size());
  DeviceBuffer<float> d_b(beta.size());
  DeviceBuffer<float> d_y(x.size());
  DeviceBuffer<float> d_inv(static_cast<std::size_t>(rows));
  DeviceBuffer<float> d_hat(x.size());
  CUDA_CHECK(cudaMemcpy(d_x.data, x.data(), x.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_g.data, gamma.data(), gamma.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b.data, beta.data(), beta.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  LaunchLayerNorm(d_x.data, d_g.data, d_b.data, d_y.data, d_inv.data,
                  d_hat.data, rows, cols, Net::kLnEps);
  std::vector<float> got(x.size());
  CUDA_CHECK(cudaMemcpy(got.data(), d_y.data, got.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::vector<float> ref;
  std::vector<float> ref_hat;
  std::vector<float> ref_inv;
  CpuLayerNorm(x, gamma, beta, rows, cols, Net::kLnEps, ref, ref_hat, ref_inv);
  const float fwd = MaxAbs(got, ref);
  bool ok = fwd <= 1e-5f;
  out << "layernorm " << name << " forward max_abs=" << fwd
      << (ok ? " ok\n" : " FAIL\n");
  if (!check_backward) {
    return ok;
  }
  return CheckLayerNormBackward(out, name, dy, gamma, ref_hat, ref_inv, d_hat,
                                d_inv, d_g, rows, cols) &&
         ok;
}

bool CheckLayerNorm(std::ostream& out) {
  bool ok = CheckLayerNormCase(out, "4x8", 4, 8, 7, false);
  ok = CheckLayerNormCase(out, "4x8-bwd", 4, 8, 8, true) && ok;
  ok = CheckLayerNormCase(out, "2x512", 2, 512, 9, true) && ok;
  return ok;
}

float CpuCe(const std::vector<float>& logits, const std::vector<int>& labels,
            int rows, int cols, std::vector<float>& dlogits) {
  dlogits.assign(logits.size(), 0.f);
  const float inv_n = 1.f / static_cast<float>(rows);
  float sum = 0.f;
  for (int r = 0; r < rows; ++r) {
    float maxv = logits[r * cols];
    for (int j = 1; j < cols; ++j) {
      maxv = std::max(maxv, logits[r * cols + j]);
    }
    float se = 0.f;
    for (int j = 0; j < cols; ++j) {
      se += std::exp(logits[r * cols + j] - maxv);
    }
    const int y = labels[r];
    sum += -(logits[r * cols + y] - maxv - std::log(se));
    for (int j = 0; j < cols; ++j) {
      const float prob = std::exp(logits[r * cols + j] - maxv) / se;
      const float truth = j == y ? 1.f : 0.f;
      dlogits[r * cols + j] = (prob - truth) * inv_n;
    }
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
  std::vector<float> got_dz(logits.size());
  CUDA_CHECK(cudaMemcpy(got_dz.data(), d_dz.data, got_dz.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::vector<float> ref_dz;
  const float ref = CpuCe(logits, labels, rows, cols, ref_dz);
  const float dz = MaxAbs(got_dz, ref_dz);
  const bool loss_ok = Close(got, ref, 1e-5f, 1e-5f);
  const bool grad_ok = dz <= 1e-5f;
  const bool ok = loss_ok && grad_ok;
  out << "softmax_ce ours=" << got << " ref=" << ref
      << (loss_ok ? " ok\n" : " FAIL\n");
  out << "softmax_dlogits max_abs=" << dz << (grad_ok ? " ok\n" : " FAIL\n");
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
    data.labels[i] = cls(rng);
    for (int p = 0; p < Net::kPix; ++p) {
      data.images[i * Net::kPix + p] = static_cast<unsigned char>(pix(rng));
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
  const int ids[4] = {ParamOffsetGamma() + 3,
                      ParamOffsetGamma() + Net::kGamma + 3, ParamOffsetF3W(),
                      ParamOffsetC1W()};
  bool ok = true;
  float max_abs = 0.f;
  float max_grad = 0.f;
  for (int id : ids) {
    std::vector<float> plus = weights;
    std::vector<float> minus = weights;
    plus[id] += kFdEps;
    minus[id] -= kFdEps;
    const float lp = LossWithWeights(net, data, plus);
    const float lm = LossWithWeights(net, data, minus);
    const float numeric = (lp - lm) / (2.f * kFdEps);
    const float analytic = grads[id];
    const float diff = std::fabs(numeric - analytic);
    max_abs = std::max(max_abs, diff);
    max_grad = std::max(max_grad, std::fabs(analytic));
    ok = Close(numeric, analytic, 2e-2f, 5e-2f) &&
         std::fabs(analytic) > 1e-5f && ok;
    out << "finite id=" << id << " numeric=" << numeric
        << " backprop=" << analytic << " abs=" << diff << '\n';
  }
  out << "finite eps=" << kFdEps << " max_abs=" << max_abs
      << " max_grad=" << max_grad << (ok ? " ok\n" : " FAIL\n");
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
  std::vector<float> input(2 * Net::kPix);
  std::vector<float> fc1(2 * Net::kHidden1);
  std::vector<float> ln(2 * Net::kHidden1);
  std::vector<float> logits(2 * Net::kClasses);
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

float EventMs(cudaEvent_t start, cudaEvent_t stop) {
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}

struct PhaseMs {
  float gather = 0.f;
  float h2d = 0.f;
  float forward = 0.f;
  float loss = 0.f;
  float backward = 0.f;
  float update = 0.f;
};

PhaseMs OnePhase(Net& net, const CifarSet& data, const std::vector<int>& index,
                 int batch, cudaEvent_t* ev) {
  std::vector<unsigned char> images;
  std::vector<int> labels;
  const auto g0 = std::chrono::steady_clock::now();
  GatherBatch(data, index, 0, batch, images, labels);
  const auto g1 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaEventRecord(ev[0]));
  net.UploadBatch(images.data(), labels.data(), batch);
  CUDA_CHECK(cudaEventRecord(ev[1]));
  net.Forward();
  CUDA_CHECK(cudaEventRecord(ev[2]));
  net.LossAccum();
  CUDA_CHECK(cudaEventRecord(ev[3]));
  net.Backward();
  CUDA_CHECK(cudaEventRecord(ev[4]));
  net.Sgd(0.01f);
  CUDA_CHECK(cudaEventRecord(ev[5]));
  PhaseMs phase;
  phase.gather = std::chrono::duration<float, std::milli>(g1 - g0).count();
  phase.h2d = EventMs(ev[0], ev[1]);
  phase.forward = EventMs(ev[1], ev[2]);
  phase.loss = EventMs(ev[2], ev[3]);
  phase.backward = EventMs(ev[3], ev[4]);
  phase.update = EventMs(ev[4], ev[5]);
  return phase;
}

float MedianField(std::vector<PhaseMs> samples, float PhaseMs::*field) {
  std::sort(samples.begin(), samples.end(),
            [field](const PhaseMs& left, const PhaseMs& right) {
              return left.*field < right.*field;
            });
  const std::size_t n = samples.size();
  if (n % 2 == 1) {
    return samples[n / 2].*field;
  }
  return 0.5f * (samples[n / 2 - 1].*field + samples[n / 2].*field);
}

PhaseMs MedianPhase(const std::vector<PhaseMs>& samples) {
  PhaseMs out;
  out.gather = MedianField(samples, &PhaseMs::gather);
  out.h2d = MedianField(samples, &PhaseMs::h2d);
  out.forward = MedianField(samples, &PhaseMs::forward);
  out.loss = MedianField(samples, &PhaseMs::loss);
  out.backward = MedianField(samples, &PhaseMs::backward);
  out.update = MedianField(samples, &PhaseMs::update);
  return out;
}

PhaseMs MeasurePhase(Net& net, const CifarSet& data, int batch, int repeats) {
  std::vector<int> index(static_cast<std::size_t>(data.n));
  std::iota(index.begin(), index.end(), 0);
  cudaEvent_t ev[6];
  for (cudaEvent_t& event : ev) {
    CUDA_CHECK(cudaEventCreate(&event));
  }
  std::vector<PhaseMs> samples(static_cast<std::size_t>(repeats));
  for (PhaseMs& sample : samples) {
    sample = OnePhase(net, data, index, batch, ev);
  }
  for (cudaEvent_t event : ev) {
    CUDA_CHECK(cudaEventDestroy(event));
  }
  return MedianPhase(samples);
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
  float loss_sum = 0.f;
  for (int start = 0; start < data.n; start += batch) {
    const int count = std::min(batch, data.n - start);
    GatherBatch(data, index, start, count, images, labels);
    net.UploadBatch(images.data(), labels.data(), count);
    net.Forward();
    net.Loss();
    loss_sum += net.ReadLoss() * static_cast<float>(count);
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
  const float loss = loss_sum / static_cast<float>(data.n);
  std::cout << "accuracy " << acc << " errors " << errors << " loss " << loss
            << '\n';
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
  const PhaseMs phase = MeasurePhase(net, data, 64, args.repeats);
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
  report << "phase batch=64 gather_ms=" << phase.gather
         << " h2d_ms=" << phase.h2d << " forward_ms=" << phase.forward
         << " loss_ms=" << phase.loss << " backward_ms=" << phase.backward
         << " update_ms=" << phase.update << '\n';
  report << "scan_ms " << scan_ms << " errors " << errors << '\n';
  const std::string text = report.str();
  WriteText(args.output, text);
  std::cout << text;
}
