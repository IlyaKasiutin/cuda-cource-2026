#pragma once

#include <cstdint>

void LaunchGrayscale(const std::uint8_t* rgb, std::uint8_t* gray, int width,
                     int height);

void LaunchSobelGlobal(const std::uint8_t* gray, std::uint8_t* output,
                       int width, int height, int block_x, int block_y);

void LaunchSobelShared(const std::uint8_t* gray, std::uint8_t* output,
                       int width, int height, int block_x, int block_y);

void LaunchSobelSlide(const std::uint8_t* gray, std::uint8_t* output, int width,
                      int height, int block_x, int block_y);

void LaunchSobelWide(const std::uint8_t* gray, std::uint8_t* output, int width,
                     int height, int block_x, int block_y);
