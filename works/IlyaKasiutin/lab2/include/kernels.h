#pragma once

struct BankTimes {
  float conflict_ms;
  float padded_ms;
  bool ok;
};

void LaunchNaive(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile);

void LaunchTiled(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile);

BankTimes LaunchBankBench(int repeats);
