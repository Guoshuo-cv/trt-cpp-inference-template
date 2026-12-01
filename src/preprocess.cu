#include "preprocess.h"

#include <cuda_runtime.h>

namespace trtdemo {

// 融合的 HWC(uint8) -> CHW(float) kernel：
// 每个线程负责一个像素的三个通道，读 3 字节、写 3 个 float，访存连续。
__global__ void hwcToChwKernel(const uint8_t* __restrict__ src,
                               float* __restrict__ dst,
                               int h, int w, bool swap_rb,
                               float m0, float m1, float m2,
                               float s0, float s1, float s2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = h * w;
    if (idx >= total) return;

    const int plane = total;
    const uint8_t* px = src + idx * 3;
    int c0 = swap_rb ? 2 : 0;
    int c2 = swap_rb ? 0 : 2;

    dst[0 * plane + idx] = (px[c0] / 255.f - m0) / s0;
    dst[1 * plane + idx] = (px[1] / 255.f - m1) / s1;
    dst[2 * plane + idx] = (px[c2] / 255.f - m2) / s2;
}

void hwcToChwNormalizeGpu(const uint8_t* src, float* dst, int h, int w,
                          bool swap_rb, const float mean[3], const float std[3],
                          cudaStream_t stream) {
    int total = h * w;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hwcToChwKernel<<<blocks, threads, 0, stream>>>(src, dst, h, w, swap_rb,
                                                   mean[0], mean[1], mean[2],
                                                   std[0], std[1], std[2]);
}

}  // namespace trtdemo
