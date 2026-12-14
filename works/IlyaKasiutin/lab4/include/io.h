#pragma once

#include <string>
#include <vector>

struct Dataset {
  std::vector<float> x;
  std::vector<float> y;
};

Dataset ReadPairs(const std::string& path);
std::vector<float> ReadValues(const std::string& path);
void WriteValues(const std::string& path, const std::vector<float>& values);
void SaveCheckpoint(const std::string& path, const std::vector<float>& weights);
std::vector<float> LoadCheckpoint(const std::string& path);
std::string CheckpointBeside(const std::string& input_path);
