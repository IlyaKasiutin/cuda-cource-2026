#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "io.h"
#include "net.h"

namespace {

constexpr int kRecord = 2 + Net::kPix;
constexpr char kMagic[4] = {'L', 'A', 'B', '5'};
constexpr int kVersion = 1;

std::ifstream OpenBinary(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail(2, "не удалось открыть входной файл: " + path);
  }
  return in;
}

void CheckLabels(int coarse, int fine) {
  if (coarse < 0 || coarse > 19 || fine < 0 || fine > 99) {
    Fail(2, "метка вне диапазона");
  }
}

std::filesystem::path CanonicalPath(const std::string& path) {
  std::error_code ec;
  const std::filesystem::path raw(path);
  const std::filesystem::path canon =
      std::filesystem::weakly_canonical(raw, ec);
  if (ec) {
    return raw.lexically_normal();
  }
  return canon;
}

bool SameExisting(const std::string& left, const std::string& right) {
  std::error_code ec;
  if (!std::filesystem::exists(left) || !std::filesystem::exists(right)) {
    return false;
  }
  return std::filesystem::equivalent(left, right, ec) && !ec;
}

}  // namespace

CifarSet ReadCifar(const std::string& path) {
  std::ifstream in = OpenBinary(path);
  in.seekg(0, std::ios::end);
  const std::streamoff bytes = in.tellg();
  if (bytes <= 0) {
    Fail(2, "пустой входной файл");
  }
  if (bytes % kRecord != 0) {
    Fail(2, "усечённый входной файл");
  }
  in.seekg(0, std::ios::beg);
  CifarSet data;
  data.n = static_cast<int>(bytes / kRecord);
  data.images.resize(static_cast<std::size_t>(data.n) * Net::kPix);
  data.labels.resize(static_cast<std::size_t>(data.n));
  for (int i = 0; i < data.n; ++i) {
    unsigned char rec[kRecord];
    in.read(reinterpret_cast<char*>(rec), kRecord);
    if (!in) {
      Fail(2, "не удалось прочитать входной файл: " + path);
    }
    CheckLabels(rec[0], rec[1]);
    data.labels[static_cast<std::size_t>(i)] = rec[1];
    unsigned char* dst =
        data.images.data() + static_cast<std::size_t>(i) * Net::kPix;
    for (int p = 0; p < Net::kPix; ++p) {
      dst[p] = rec[2 + p];
    }
  }
  return data;
}

void WritePreds(const std::string& path, const std::vector<int>& pred) {
  std::ofstream out(path);
  if (!out) {
    Fail(1, "не удалось записать результат: " + path);
  }
  for (int value : pred) {
    out << value << '\n';
    if (!out) {
      Fail(1, "не удалось записать результат: " + path);
    }
  }
}

void SaveCheckpoint(const std::string& path, const Checkpoint& ckpt) {
  if (static_cast<int>(ckpt.weights.size()) != Net::kParams) {
    Fail(1, "внутренняя ошибка: число весов");
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    Fail(1, "не удалось записать чекпоинт: " + path);
  }
  const int n_params = Net::kParams;
  out.write(kMagic, 4);
  out.write(reinterpret_cast<const char*>(&kVersion), sizeof(int));
  out.write(reinterpret_cast<const char*>(&n_params), sizeof(int));
  out.write(reinterpret_cast<const char*>(ckpt.mean), 3 * sizeof(float));
  out.write(reinterpret_cast<const char*>(ckpt.stdev), 3 * sizeof(float));
  out.write(reinterpret_cast<const char*>(ckpt.weights.data()),
            static_cast<std::streamsize>(ckpt.weights.size() * sizeof(float)));
  if (!out) {
    Fail(1, "не удалось записать чекпоинт: " + path);
  }
}

Checkpoint LoadCheckpoint(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail(2, "не удалось открыть чекпоинт: " + path);
  }
  in.seekg(0, std::ios::end);
  const std::streamoff bytes = in.tellg();
  if (bytes <= 0) {
    Fail(2, "пустой чекпоинт: " + path);
  }
  in.seekg(0, std::ios::beg);
  char magic[4] = {};
  int version = 0;
  int n_params = 0;
  Checkpoint ckpt;
  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&version), sizeof(int));
  in.read(reinterpret_cast<char*>(&n_params), sizeof(int));
  in.read(reinterpret_cast<char*>(ckpt.mean), 3 * sizeof(float));
  in.read(reinterpret_cast<char*>(ckpt.stdev), 3 * sizeof(float));
  if (!in || magic[0] != kMagic[0] || magic[1] != kMagic[1] ||
      magic[2] != kMagic[2] || magic[3] != kMagic[3] || version != kVersion ||
      n_params != Net::kParams) {
    Fail(2, "повреждённый чекпоинт: " + path);
  }
  ckpt.weights.resize(static_cast<std::size_t>(n_params));
  in.read(reinterpret_cast<char*>(ckpt.weights.data()),
          static_cast<std::streamsize>(n_params * sizeof(float)));
  if (!in || in.peek() != EOF) {
    Fail(2, "повреждённый чекпоинт: " + path);
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(ckpt.mean[c]) || !std::isfinite(ckpt.stdev[c]) ||
        ckpt.stdev[c] <= 0.f) {
      Fail(2, "повреждённый чекпоинт: " + path);
    }
  }
  return ckpt;
}

std::string CheckpointBeside(const std::string& input_path) {
  const std::filesystem::path path(input_path);
  const std::filesystem::path dir = path.parent_path();
  if (dir.empty()) {
    return "model.ckpt";
  }
  return (dir / "model.ckpt").string();
}

void ComputeNorm(const CifarSet& data, float mean[3], float stdev[3]) {
  double sum[3] = {0.0, 0.0, 0.0};
  double sumsq[3] = {0.0, 0.0, 0.0};
  const int plane = Net::kImg * Net::kImg;
  const double count = static_cast<double>(data.n) * plane;
  for (int i = 0; i < data.n; ++i) {
    const unsigned char* img =
        data.images.data() + static_cast<std::size_t>(i) * Net::kPix;
    for (int c = 0; c < 3; ++c) {
      for (int p = 0; p < plane; ++p) {
        const double v = img[c * plane + p] / 255.0;
        sum[c] += v;
        sumsq[c] += v * v;
      }
    }
  }
  for (int c = 0; c < 3; ++c) {
    const double mu = sum[c] / count;
    double var = sumsq[c] / count - mu * mu;
    if (var < 1e-12) {
      var = 1e-12;
    }
    mean[c] = static_cast<float>(mu);
    stdev[c] = static_cast<float>(std::sqrt(var));
  }
}

void RejectOutputConflict(const std::string& output, const std::string& other) {
  if (SameExisting(output, other) ||
      CanonicalPath(output) == CanonicalPath(other)) {
    Fail(1, "выход совпадает с входом или весами");
  }
}
