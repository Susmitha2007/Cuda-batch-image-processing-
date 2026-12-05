// image_io.h - Minimal, dependency-free PNM (PPM/PGM) reader and writer.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// An 8-bit image stored row-major with interleaved channels (RGBRGB... or gray).
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;               // 3 for PPM (P6), 1 for PGM (P5)
    std::vector<uint8_t> data;

    size_t pixels() const { return static_cast<size_t>(width) * height; }
};

// Reads a binary PPM (P6) or PGM (P5) file with maxval 255.
// Returns false and fills `err` on failure.
bool readPNM(const std::string& path, Image& img, std::string& err);

// Writes a single-channel 8-bit buffer as a binary PGM (P5).
bool writePGM(const std::string& path, const uint8_t* data, int width, int height);
