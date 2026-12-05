// cpu_reference.h - Single-threaded CPU versions of each pipeline stage.
// Used to (1) validate the GPU output and (2) measure the speedup.
#pragma once

#include <cstdint>
#include <vector>

namespace cpu {

// RGB (interleaved) -> grayscale using ITU-R BT.601 weights (0.299, 0.587, 0.114).
void rgbToGray(const uint8_t* rgb, uint8_t* gray, int width, int height);

// Box (mean) filter of size `k` x `k` (k odd) with replicated borders.
void boxFilter(const uint8_t* src, uint8_t* dst, int width, int height, int k);

// 3x3 Sobel edge magnitude |Gx| + |Gy|, clamped to 255, replicated borders.
void sobel(const uint8_t* src, uint8_t* dst, int width, int height);

// Largest absolute per-pixel difference between two equally sized buffers.
int maxAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b);

}  // namespace cpu
