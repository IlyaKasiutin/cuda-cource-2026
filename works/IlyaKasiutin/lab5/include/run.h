#pragma once

#include <string>

struct Args {
  std::string input;
  std::string output;
  std::string mode = "eval";
  int seed = 42;
  float lr = 0.05f;
  int batch = 64;
  int epochs = 20;
  int repeats = 20;
};

void RunTrain(const Args& args);
void RunEval(const Args& args);
void RunCheck(const Args& args);
void RunBench(const Args& args);
