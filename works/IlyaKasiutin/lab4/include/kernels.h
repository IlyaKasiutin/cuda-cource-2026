#pragma once

void LaunchScale(const float* in, float* out, int n, float scale);

void LaunchAddBias(float* data, const float* bias, int rows, int cols);

void LaunchLossGrad(const float* pred, const float* target, float* grad,
                    float* squared, int n);

void LaunchReduceSum(const float* in, float* partial, float* out, int n,
                     float scale);

void LaunchSumColumns(const float* data, float* out, int rows, int cols);

void LaunchSgd(float* param, const float* grad, int n, float lr);

void LaunchAddScalar(float* acc, const float* value);
