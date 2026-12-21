#pragma once

#include <string>
#include <vector>

struct CifarSet {
  std::vector<unsigned char> images;
  std::vector<int> labels;
  int n = 0;
};

struct Checkpoint {
  std::vector<float> weights;
  float mean[3] = {0.f, 0.f, 0.f};
  float stdev[3] = {1.f, 1.f, 1.f};
};

CifarSet ReadCifar(const std::string& path);
void WritePreds(const std::string& path, const std::vector<int>& pred);
void SaveCheckpoint(const std::string& path, const Checkpoint& ckpt);
Checkpoint LoadCheckpoint(const std::string& path);
std::string CheckpointBeside(const std::string& input_path);
void ComputeNorm(const CifarSet& data, float mean[3], float stdev[3]);
void RejectOutputConflict(const std::string& output, const std::string& other);
