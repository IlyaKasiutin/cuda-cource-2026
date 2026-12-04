#pragma once

void LaunchNaive(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile);

void LaunchTiled(const float* a, const float* b, float* c, int m, int k, int n,
                 int tile);

void LaunchBankRead(const float* input, float* output, int tiles, int iters,
                    bool padded);
