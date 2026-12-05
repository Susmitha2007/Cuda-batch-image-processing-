// main.cu - Batch driver: walks an input directory, runs every image through the
// GPU pipeline, validates against the CPU reference and logs per-image timings.
//
// Usage: batch_image_processor --input DIR [--output DIR] [--csv FILE]
//                              [--box K] [--block N] [--limit N] [--no-cpu]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "gpu_pipeline.h"
#include "image_io.h"

namespace fs = std::filesystem;

namespace {

struct Options {
    std::string inputDir;
    std::string outputDir = "data/output";
    std::string csvPath = "results/performance.csv";
    int boxSize = 5;
    int blockDim = 16;
    int limit = 0;          // 0 = process every image found
    bool runCpu = true;
};

void printUsage(const char* prog) {
    std::printf(
        "Usage: %s --input DIR [options]\n\n"
        "Runs every .ppm/.pgm image in DIR through a GPU pipeline:\n"
        "  RGB->gray (NPP)  ->  KxK box filter (NPP)  ->  Sobel edges (CUDA kernel)\n\n"
        "Options:\n"
        "  --input DIR    folder of input images (required)\n"
        "  --output DIR   folder for output PGMs        (default data/output)\n"
        "  --csv FILE     per-image timing log          (default results/performance.csv)\n"
        "  --box K        box filter size, odd, 3..15   (default 5)\n"
        "  --block N      CUDA block is N x N, 1..32    (default 16)\n"
        "  --limit N      process at most N images      (default all)\n"
        "  --no-cpu       skip CPU reference (no validation or speedup)\n"
        "  --help         show this message\n",
        prog);
}

bool parseArgs(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (a == "--input") opt.inputDir = next("--input");
        else if (a == "--output") opt.outputDir = next("--output");
        else if (a == "--csv") opt.csvPath = next("--csv");
        else if (a == "--box") opt.boxSize = std::atoi(next("--box"));
        else if (a == "--block") opt.blockDim = std::atoi(next("--block"));
        else if (a == "--limit") opt.limit = std::atoi(next("--limit"));
        else if (a == "--no-cpu") opt.runCpu = false;
        else if (a == "--help" || a == "-h") { printUsage(argv[0]); std::exit(EXIT_SUCCESS); }
        else {
            std::fprintf(stderr, "Unknown option: %s\n\n", a.c_str());
            return false;
        }
    }
    if (opt.inputDir.empty()) {
        std::fprintf(stderr, "--input is required\n\n");
        return false;
    }
    if (opt.boxSize < 3 || opt.boxSize > 15 || opt.boxSize % 2 == 0) {
        std::fprintf(stderr, "--box must be an odd number between 3 and 15\n");
        return false;
    }
    if (opt.blockDim < 1 || opt.blockDim > 32) {
        std::fprintf(stderr, "--block must be between 1 and 32\n");
        return false;
    }
    return true;
}

std::vector<fs::path> listImages(const std::string& dir) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".ppm" || ext == ".pgm") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }
    if (!fs::is_directory(opt.inputDir)) {
        std::fprintf(stderr, "Input directory not found: %s\n", opt.inputDir.c_str());
        return EXIT_FAILURE;
    }

    std::vector<fs::path> files = listImages(opt.inputDir);
    if (opt.limit > 0 && static_cast<int>(files.size()) > opt.limit) files.resize(opt.limit);
    if (files.empty()) {
        std::fprintf(stderr, "No .ppm/.pgm images found in %s\n", opt.inputDir.c_str());
        return EXIT_FAILURE;
    }

    fs::create_directories(opt.outputDir);
    if (fs::path(opt.csvPath).has_parent_path()) fs::create_directories(fs::path(opt.csvPath).parent_path());

    std::printf("=== GPU-Accelerated Batch Image Processing ===\n");
    GpuPipeline::printDeviceInfo();
    std::printf("Images         : %zu from %s\n", files.size(), opt.inputDir.c_str());
    std::printf("Pipeline       : gray(NPP) -> box %dx%d (NPP) -> Sobel (CUDA, %dx%d blocks)\n\n",
                opt.boxSize, opt.boxSize, opt.blockDim, opt.blockDim);

    GpuPipeline gpu(opt.blockDim, opt.boxSize);

    // Warm-up run so CUDA/NPP initialisation is not charged to the first image.
    {
        Image warm;
        warm.width = warm.height = 64;
        warm.channels = 3;
        warm.data.assign(warm.pixels() * 3, 128);
        GpuOutputs scratch;
        gpu.process(warm, scratch);
    }

    std::ofstream csv(opt.csvPath);
    csv << "image,width,height,megapixels,gpu_compute_ms,gpu_total_ms,cpu_ms,"
           "speedup_compute,speedup_total,maxdiff_gray,maxdiff_blur,maxdiff_edges,status\n";

    double sumMp = 0, sumGpuCompute = 0, sumGpuTotal = 0, sumCpu = 0;
    int processed = 0, passed = 0, failed = 0, skipped = 0;
    const auto batchStart = std::chrono::steady_clock::now();

    for (const fs::path& file : files) {
        Image img;
        std::string err;
        if (!readPNM(file.string(), img, err)) {
            std::fprintf(stderr, "  skip %-28s %s\n", file.filename().string().c_str(), err.c_str());
            ++skipped;
            continue;
        }

        GpuOutputs g;
        const GpuTimings t = gpu.process(img, g);

        const std::string stem = (fs::path(opt.outputDir) / file.stem()).string();
        writePGM(stem + "_gray.pgm", g.gray.data(), img.width, img.height);
        writePGM(stem + "_blur.pgm", g.blur.data(), img.width, img.height);
        writePGM(stem + "_edges.pgm", g.edges.data(), img.width, img.height);

        const double mp = img.pixels() / 1.0e6;
        double cpuMs = 0;
        int dGray = -1, dBlur = -1, dEdges = -1;
        std::string status = "NOT_CHECKED";

        if (opt.runCpu) {
            const size_t n = img.pixels();
            std::vector<uint8_t> cGray(n), cBlur(n), cEdges(n);

            // Timed: the full CPU pipeline on its own data.
            const auto c0 = std::chrono::steady_clock::now();
            if (img.channels == 3) cpu::rgbToGray(img.data.data(), cGray.data(), img.width, img.height);
            else cGray = img.data;
            cpu::boxFilter(cGray.data(), cBlur.data(), img.width, img.height, opt.boxSize);
            cpu::sobel(cBlur.data(), cEdges.data(), img.width, img.height);
            cpuMs = msSince(c0);

            // Untimed: validate each GPU stage against the CPU applied to the GPU's
            // own input for that stage, so a rounding difference in one stage
            // is not amplified by the next.
            std::vector<uint8_t> refBlur(n), refEdges(n);
            cpu::boxFilter(g.gray.data(), refBlur.data(), img.width, img.height, opt.boxSize);
            cpu::sobel(g.blur.data(), refEdges.data(), img.width, img.height);
            dGray = cpu::maxAbsDiff(g.gray, cGray);
            dBlur = cpu::maxAbsDiff(g.blur, refBlur);
            dEdges = cpu::maxAbsDiff(g.edges, refEdges);

            // NPP rounds slightly differently from integer CPU code, so allow
            // +/-1 on the NPP stages; the custom Sobel kernel must match exactly.
            const bool ok = dGray <= 1 && dBlur <= 1 && dEdges == 0;
            status = ok ? "PASS" : "FAIL";
            ok ? ++passed : ++failed;
            sumCpu += cpuMs;
        }

        sumMp += mp;
        sumGpuCompute += t.computeMs;
        sumGpuTotal += t.totalMs;
        ++processed;

        const double spC = (opt.runCpu && t.computeMs > 0) ? cpuMs / t.computeMs : 0;
        const double spT = (opt.runCpu && t.totalMs > 0) ? cpuMs / t.totalMs : 0;

        std::printf("[%3d/%zu] %-26s %5dx%-5d gpu %7.3f ms (%7.3f w/ copies)", processed,
                    files.size(), file.filename().string().c_str(), img.width, img.height,
                    t.computeMs, t.totalMs);
        if (opt.runCpu) std::printf("  cpu %8.2f ms  x%-6.1f %s", cpuMs, spC, status.c_str());
        std::printf("\n");

        csv << file.filename().string() << ',' << img.width << ',' << img.height << ',' << mp << ','
            << t.computeMs << ',' << t.totalMs << ',' << cpuMs << ',' << spC << ',' << spT << ','
            << dGray << ',' << dBlur << ',' << dEdges << ',' << status << '\n';
    }

    const double wallMs = msSince(batchStart);

    std::printf("\n=== Summary ===\n");
    std::printf("Processed      : %d images (%d skipped), %.2f megapixels total\n", processed,
                skipped, sumMp);
    std::printf("GPU compute    : %.2f ms  (%.1f MPix/s)\n", sumGpuCompute,
                sumGpuCompute > 0 ? sumMp / (sumGpuCompute / 1000.0) : 0.0);
    std::printf("GPU w/ copies  : %.2f ms  (%.1f MPix/s)\n", sumGpuTotal,
                sumGpuTotal > 0 ? sumMp / (sumGpuTotal / 1000.0) : 0.0);
    if (opt.runCpu) {
        std::printf("CPU reference  : %.2f ms  (%.1f MPix/s)\n", sumCpu,
                    sumCpu > 0 ? sumMp / (sumCpu / 1000.0) : 0.0);
        std::printf("Speedup        : x%.1f compute-only, x%.1f including transfers\n",
                    sumGpuCompute > 0 ? sumCpu / sumGpuCompute : 0.0,
                    sumGpuTotal > 0 ? sumCpu / sumGpuTotal : 0.0);
        std::printf("Validation     : %d PASS, %d FAIL\n", passed, failed);
    }
    std::printf("Wall time      : %.2f ms (includes disk I/O and CPU reference)\n", wallMs);
    std::printf("Outputs        : %s   Log: %s\n", opt.outputDir.c_str(), opt.csvPath.c_str());

    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
