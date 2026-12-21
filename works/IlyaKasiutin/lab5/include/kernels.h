#pragma once

void LaunchAddBias(float* data, const float* bias, int rows, int cols);

void LaunchSgd(float* param, const float* grad, int n, float lr);

void LaunchSumRows(const float* data, float* out, int rows, int cols);

void LaunchReduceSum(const float* in, float* partial, float* out, int n,
                     float scale);

void LaunchAddScalar(float* acc, const float* value);

void LaunchPackNorm(const unsigned char* images, float* out, int n,
                    const float* mean, const float* stdev);

void LaunchLayerNorm(const float* x, const float* gamma, const float* beta,
                     float* y, float* mean, float* inv_std, float* xhat,
                     int rows, int cols, float eps);

void LaunchLayerNormBackward(const float* dy, const float* xhat,
                             const float* inv_std, const float* gamma,
                             float* dx, int rows, int cols);

void LaunchLayerNormParamGrad(const float* dy, const float* xhat, float* dgamma,
                              float* dbeta, int rows, int cols);

void LaunchSoftmaxCe(const float* logits, const int* labels, float* losses,
                     float* dlogits, int rows, int cols, float inv_n);

void LaunchArgMax(const float* logits, int* pred, int rows, int cols);

void LaunchErrorMask(const int* pred, const int* labels, int* mask, int n);

void LaunchExclusiveScan(const int* in, int* out, int n);

int CompactFromMask(const int* mask, int* indices, int n);
