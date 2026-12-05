// image_io.cpp - PPM/PGM loading and saving.
#include "image_io.h"

#include <cctype>
#include <fstream>

namespace {

// Skips whitespace and '#' comment lines inside a PNM header.
void skipWhitespaceAndComments(std::istream& in) {
    int c;
    while ((c = in.peek()) != EOF) {
        if (std::isspace(c)) {
            in.get();
        } else if (c == '#') {
            std::string line;
            std::getline(in, line);
        } else {
            break;
        }
    }
}

}  // namespace

bool readPNM(const std::string& path, Image& img, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open file";
        return false;
    }

    std::string magic;
    in >> magic;
    if (magic != "P6" && magic != "P5") {
        err = "unsupported format '" + magic + "' (expected P6 or P5)";
        return false;
    }

    int maxval = 0;
    skipWhitespaceAndComments(in);
    in >> img.width;
    skipWhitespaceAndComments(in);
    in >> img.height;
    skipWhitespaceAndComments(in);
    in >> maxval;
    if (!in || img.width <= 0 || img.height <= 0 || maxval != 255) {
        err = "invalid header (only 8-bit images with maxval 255 are supported)";
        return false;
    }
    in.get();  // exactly one whitespace byte separates the header from pixel data

    img.channels = (magic == "P6") ? 3 : 1;
    const size_t bytes = img.pixels() * img.channels;
    img.data.resize(bytes);
    in.read(reinterpret_cast<char*>(img.data.data()), static_cast<std::streamsize>(bytes));
    if (static_cast<size_t>(in.gcount()) != bytes) {
        err = "file is truncated";
        return false;
    }
    return true;
}

bool writePGM(const std::string& path, const uint8_t* data, int width, int height) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P5\n" << width << " " << height << "\n255\n";
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(static_cast<size_t>(width) * height));
    return static_cast<bool>(out);
}
