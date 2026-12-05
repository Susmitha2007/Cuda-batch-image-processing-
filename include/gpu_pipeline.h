// gpu_pipeline.h - GPU image pipeline: NPP grayscale -> NPP box filter -> custom CUDA Sobel.
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <npp.h>

#include "image_io.h"

struct GpuTimings {
    float computeMs = 0.0f;  // NPP + kernel time only
    float totalMs = 0.0f;    // includes host<->device copies
};

struct GpuOutputs {
    std::vector<uint8_t> gray;
    std::vector<uint8_t> blur;
    std::vector<uint8_t> edges;
};

// Owns a CUDA stream, NPP stream context, timing events and pitched device
// buffers. Buffers are reused across the batch and only grow when a larger
// image arrives, so a batch of N images does not cost N allocations.
class GpuPipeline {
public:
    GpuPipeline(int blockDim, int boxSize);
    ~GpuPipeline();
    GpuPipeline(const GpuPipeline&) = delete;
    GpuPipeline& operator=(const GpuPipeline&) = delete;

    GpuTimings process(const Image& in, GpuOutputs& out);

    static void printDeviceInfo();

private:
    void ensureCapacity(int width, int height);
    void releaseBuffers();

    int blockDim_;
    int boxSize_;
    cudaStream_t stream_ = nullptr;
    NppStreamContext nppCtx_{};
    cudaEvent_t evStart_ = nullptr, evComputeStart_ = nullptr, evComputeEnd_ = nullptr,
                evEnd_ = nullptr;

    uint8_t* dRgb_ = nullptr;
    uint8_t* dGray_ = nullptr;
    uint8_t* dBlur_ = nullptr;
    uint8_t* dEdges_ = nullptr;
    size_t pitchRgb_ = 0, pitchGray_ = 0, pitchBlur_ = 0, pitchEdges_ = 0;
    int capWidth_ = 0, capHeight_ = 0;
};
