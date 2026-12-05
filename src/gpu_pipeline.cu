// gpu_pipeline.cu - Device-side implementation of the batch image pipeline.
//
// Stage 1: RGB -> gray        (NPP: nppiRGBToGray_8u_C3C1R_Ctx)
// Stage 2: k x k box filter   (NPP: nppiFilterBoxBorder_8u_C1R_Ctx, replicate border)
// Stage 3: Sobel edge filter  (custom CUDA kernel, shared-memory tiled)
#include "gpu_pipeline.h"

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_), \
                         __FILE__, __LINE__);                                         \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

// NPP returns negative codes for errors and positive codes for warnings.
#define NPP_CHECK(call)                                                               \
    do {                                                                              \
        NppStatus st_ = (call);                                                       \
        if (st_ < 0) {                                                                \
            std::fprintf(stderr, "NPP error %d at %s:%d\n", static_cast<int>(st_),     \
                         __FILE__, __LINE__);                                         \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

namespace {

constexpr int kMaxBlockDim = 32;

__device__ __forceinline__ int clampDev(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Each block loads a (blockDim + 2) x (blockDim + 2) tile (1-pixel halo) into
// shared memory so every input pixel is read from global memory once per block
// instead of nine times.
__global__ void sobelTiledKernel(const uint8_t* __restrict__ src, size_t srcPitch,
                                 uint8_t* __restrict__ dst, size_t dstPitch,
                                 int width, int height) {
    __shared__ uint8_t tile[kMaxBlockDim + 2][kMaxBlockDim + 2];

    const int bx = blockDim.x, by = blockDim.y;
    const int originX = blockIdx.x * bx - 1;
    const int originY = blockIdx.y * by - 1;

    // Cooperative load of tile + halo, replicating image borders.
    for (int ty = threadIdx.y; ty < by + 2; ty += by) {
        for (int tx = threadIdx.x; tx < bx + 2; tx += bx) {
            const int gx = clampDev(originX + tx, 0, width - 1);
            const int gy = clampDev(originY + ty, 0, height - 1);
            tile[ty][tx] = src[gy * srcPitch + gx];
        }
    }
    __syncthreads();

    const int x = blockIdx.x * bx + threadIdx.x;
    const int y = blockIdx.y * by + threadIdx.y;
    if (x >= width || y >= height) return;

    const int cx = threadIdx.x + 1, cy = threadIdx.y + 1;
    const int gxv = -tile[cy - 1][cx - 1] - 2 * tile[cy][cx - 1] - tile[cy + 1][cx - 1]
                    + tile[cy - 1][cx + 1] + 2 * tile[cy][cx + 1] + tile[cy + 1][cx + 1];
    const int gyv = -tile[cy - 1][cx - 1] - 2 * tile[cy - 1][cx] - tile[cy - 1][cx + 1]
                    + tile[cy + 1][cx - 1] + 2 * tile[cy + 1][cx] + tile[cy + 1][cx + 1];
    const int mag = abs(gxv) + abs(gyv);
    dst[y * dstPitch + x] = static_cast<uint8_t>(mag > 255 ? 255 : mag);
}

NppStreamContext makeNppContext(cudaStream_t stream) {
    NppStreamContext ctx{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    ctx.hStream = stream;
    ctx.nCudaDeviceId = device;
    ctx.nMultiProcessorCount = prop.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                                      cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                                      cudaDevAttrComputeCapabilityMinor, device));
    CUDA_CHECK(cudaStreamGetFlags(stream, &ctx.nStreamFlags));
    return ctx;
}

}  // namespace

GpuPipeline::GpuPipeline(int blockDim, int boxSize) : blockDim_(blockDim), boxSize_(boxSize) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    nppCtx_ = makeNppContext(stream_);
    CUDA_CHECK(cudaEventCreate(&evStart_));
    CUDA_CHECK(cudaEventCreate(&evComputeStart_));
    CUDA_CHECK(cudaEventCreate(&evComputeEnd_));
    CUDA_CHECK(cudaEventCreate(&evEnd_));
}

GpuPipeline::~GpuPipeline() {
    releaseBuffers();
    cudaEventDestroy(evStart_);
    cudaEventDestroy(evComputeStart_);
    cudaEventDestroy(evComputeEnd_);
    cudaEventDestroy(evEnd_);
    cudaStreamDestroy(stream_);
}

void GpuPipeline::releaseBuffers() {
    cudaFree(dRgb_);
    cudaFree(dGray_);
    cudaFree(dBlur_);
    cudaFree(dEdges_);
    dRgb_ = dGray_ = dBlur_ = dEdges_ = nullptr;
    capWidth_ = capHeight_ = 0;
}

void GpuPipeline::ensureCapacity(int width, int height) {
    if (width <= capWidth_ && height <= capHeight_) return;
    const int w = width > capWidth_ ? width : capWidth_;
    const int h = height > capHeight_ ? height : capHeight_;
    releaseBuffers();
    CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&dRgb_), &pitchRgb_, w * 3, h));
    CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&dGray_), &pitchGray_, w, h));
    CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&dBlur_), &pitchBlur_, w, h));
    CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&dEdges_), &pitchEdges_, w, h));
    capWidth_ = w;
    capHeight_ = h;
}

GpuTimings GpuPipeline::process(const Image& in, GpuOutputs& out) {
    const int w = in.width, h = in.height;
    ensureCapacity(w, h);
    const NppiSize roi{w, h};

    out.gray.resize(in.pixels());
    out.blur.resize(in.pixels());
    out.edges.resize(in.pixels());

    CUDA_CHECK(cudaEventRecord(evStart_, stream_));

    // Host -> device. Grayscale (P5) input skips the color-conversion stage.
    if (in.channels == 3) {
        CUDA_CHECK(cudaMemcpy2DAsync(dRgb_, pitchRgb_, in.data.data(), w * 3, w * 3, h,
                                     cudaMemcpyHostToDevice, stream_));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(dGray_, pitchGray_, in.data.data(), w, w, h,
                                     cudaMemcpyHostToDevice, stream_));
    }

    CUDA_CHECK(cudaEventRecord(evComputeStart_, stream_));

    if (in.channels == 3) {
        NPP_CHECK(nppiRGBToGray_8u_C3C1R_Ctx(dRgb_, static_cast<int>(pitchRgb_), dGray_,
                                             static_cast<int>(pitchGray_), roi, nppCtx_));
    }

    const NppiSize mask{boxSize_, boxSize_};
    const NppiPoint anchor{boxSize_ / 2, boxSize_ / 2};
    NPP_CHECK(nppiFilterBoxBorder_8u_C1R_Ctx(dGray_, static_cast<Npp32s>(pitchGray_), roi,
                                             NppiPoint{0, 0}, dBlur_,
                                             static_cast<Npp32s>(pitchBlur_), roi, mask, anchor,
                                             NPP_BORDER_REPLICATE, nppCtx_));

    const dim3 block(blockDim_, blockDim_);
    const dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    sobelTiledKernel<<<grid, block, 0, stream_>>>(dBlur_, pitchBlur_, dEdges_, pitchEdges_, w, h);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(evComputeEnd_, stream_));

    // Device -> host for all three stage outputs.
    CUDA_CHECK(cudaMemcpy2DAsync(out.gray.data(), w, dGray_, pitchGray_, w, h,
                                 cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpy2DAsync(out.blur.data(), w, dBlur_, pitchBlur_, w, h,
                                 cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpy2DAsync(out.edges.data(), w, dEdges_, pitchEdges_, w, h,
                                 cudaMemcpyDeviceToHost, stream_));

    CUDA_CHECK(cudaEventRecord(evEnd_, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    GpuTimings t;
    CUDA_CHECK(cudaEventElapsedTime(&t.computeMs, evComputeStart_, evComputeEnd_));
    CUDA_CHECK(cudaEventElapsedTime(&t.totalMs, evStart_, evEnd_));
    return t;
}

void GpuPipeline::printDeviceInfo() {
    int device = 0, runtime = 0, driver = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    const NppLibraryVersion* npp = nppGetLibVersion();
    std::printf("GPU            : %s (compute %d.%d, %d SMs, %.1f GB)\n", prop.name, prop.major,
                prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("CUDA runtime   : %d.%d   driver: %d.%d\n", runtime / 1000, (runtime % 1000) / 10,
                driver / 1000, (driver % 1000) / 10);
    std::printf("NPP version    : %d.%d.%d\n", npp->major, npp->minor, npp->build);
}
