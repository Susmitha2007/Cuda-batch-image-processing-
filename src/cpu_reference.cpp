// cpu_reference.cpp - CPU reference implementations of the pipeline stages.
#include "cpu_reference.h"

#include <algorithm>
#include <cstdlib>

namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

}  // namespace

namespace cpu {

void rgbToGray(const uint8_t* rgb, uint8_t* gray, int width, int height) {
    const size_t n = static_cast<size_t>(width) * height;
    for (size_t i = 0; i < n; ++i) {
        const int r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
        gray[i] = static_cast<uint8_t>((299 * r + 587 * g + 114 * b + 500) / 1000);
    }
}

void boxFilter(const uint8_t* src, uint8_t* dst, int width, int height, int k) {
    const int r = k / 2;
    const int count = k * k;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            for (int dy = -r; dy <= r; ++dy) {
                const int yy = clampi(y + dy, 0, height - 1);
                for (int dx = -r; dx <= r; ++dx) {
                    const int xx = clampi(x + dx, 0, width - 1);
                    sum += src[static_cast<size_t>(yy) * width + xx];
                }
            }
            dst[static_cast<size_t>(y) * width + x] = static_cast<uint8_t>((sum + count / 2) / count);
        }
    }
}

void sobel(const uint8_t* src, uint8_t* dst, int width, int height) {
    auto at = [&](int x, int y) {
        return static_cast<int>(src[static_cast<size_t>(clampi(y, 0, height - 1)) * width +
                                    clampi(x, 0, width - 1)]);
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int gx = -at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1)
                           + at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1);
            const int gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1)
                           + at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
            dst[static_cast<size_t>(y) * width + x] =
                static_cast<uint8_t>(std::min(255, std::abs(gx) + std::abs(gy)));
        }
    }
}

int maxAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    int worst = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        worst = std::max(worst, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
    }
    return worst;
}

}  // namespace cpu
