#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

#include "cuda_check.h"
#include "io.h"
#include "net.h"

namespace {

bool Blank(const std::string& line) {
  for (unsigned char ch : line) {
    if (!std::isspace(ch)) {
      return false;
    }
  }
  return true;
}

std::vector<float> ParseLine(const std::string& line) {
  std::istringstream in(line);
  std::vector<float> values;
  float value = 0.f;
  while (in >> value) {
    if (!std::isfinite(value)) {
      Fail(2, "нечисловое значение во входном файле");
    }
    values.push_back(value);
  }
  std::string rest;
  in.clear();
  if (in >> rest) {
    Fail(2, "лишний текст во входной строке");
  }
  return values;
}

void ExpectCount(const std::vector<float>& values, int expected) {
  if (static_cast<int>(values.size()) != expected) {
    Fail(2, "неверное число значений в строке");
  }
}

std::ifstream OpenInput(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    Fail(2, "не удалось открыть входной файл: " + path);
  }
  return in;
}

void WriteFloats(std::ostream& out, const std::vector<float>& values) {
  out << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (float value : values) {
    out << value << '\n';
    if (!out) {
      Fail(1, "не удалось записать результат");
    }
  }
}

}  // namespace

Dataset ReadPairs(const std::string& path) {
  std::ifstream in = OpenInput(path);
  Dataset data;
  std::string line;
  while (std::getline(in, line)) {
    if (Blank(line)) {
      continue;
    }
    const std::vector<float> values = ParseLine(line);
    ExpectCount(values, 2);
    data.x.push_back(values[0]);
    data.y.push_back(values[1]);
  }
  if (in.bad()) {
    Fail(2, "не удалось прочитать входной файл: " + path);
  }
  return data;
}

std::vector<float> ReadValues(const std::string& path) {
  std::ifstream in = OpenInput(path);
  std::vector<float> values;
  std::string line;
  while (std::getline(in, line)) {
    if (Blank(line)) {
      continue;
    }
    const std::vector<float> row = ParseLine(line);
    ExpectCount(row, 1);
    values.push_back(row[0]);
  }
  if (in.bad()) {
    Fail(2, "не удалось прочитать входной файл: " + path);
  }
  return values;
}

void WriteValues(const std::string& path, const std::vector<float>& values) {
  std::ofstream out(path);
  if (!out) {
    Fail(1, "не удалось записать результат: " + path);
  }
  WriteFloats(out, values);
}

void SaveCheckpoint(const std::string& path,
                    const std::vector<float>& weights) {
  if (static_cast<int>(weights.size()) != Net::kParams) {
    Fail(1, "внутренняя ошибка: число весов");
  }
  std::ofstream out(path);
  if (!out) {
    Fail(1, "не удалось записать чекпоинт: " + path);
  }
  out << "lab4 " << Net::kHidden << '\n';
  WriteFloats(out, weights);
}

std::vector<float> LoadCheckpoint(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    Fail(2, "не удалось открыть чекпоинт: " + path);
  }
  std::string magic;
  int hidden = 0;
  if (!(in >> magic >> hidden) || magic != "lab4" || hidden != Net::kHidden) {
    Fail(2, "повреждённый чекпоинт: " + path);
  }
  std::vector<float> weights;
  float value = 0.f;
  while (in >> value) {
    if (!std::isfinite(value)) {
      Fail(2, "повреждённый чекпоинт: " + path);
    }
    weights.push_back(value);
  }
  if (static_cast<int>(weights.size()) != Net::kParams) {
    Fail(2, "повреждённый чекпоинт: " + path);
  }
  return weights;
}

std::string CheckpointBeside(const std::string& input_path) {
  const std::filesystem::path path(input_path);
  const std::filesystem::path dir = path.parent_path();
  if (dir.empty()) {
    return "model.ckpt";
  }
  return (dir / "model.ckpt").string();
}
