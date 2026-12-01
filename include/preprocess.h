#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>

#include "types.h"

namespace trtdemo {

// letterbox：等比缩放 + 灰色填充，保持宽高比，避免工业场景的细长缺陷被拉伸变形。
// 返回 8UC3 的 BGR 图，尺寸严格等于 dst_w x dst_h。
cv::Mat letterboxImage(const cv::Mat& src, int dst_w, int dst_h, LetterboxInfo& info);

// CPU 版 HWC(uint8,BGR) -> CHW(float, RGB,归一化)
void hwcToChwNormalizeCpu(const uint8_t* src, float* dst, int h, int w,
                          bool swap_rb, const float mean[3], const float std[3]);

// CUDA 版：同上，异步执行在 stream 上
void hwcToChwNormalizeGpu(const uint8_t* src, float* dst, int h, int w,
                          bool swap_rb, const float mean[3], const float std[3],
                          cudaStream_t stream);

// 把网络输出框（已 letterbox 到 dst_w x dst_h 的坐标系）映射回原图坐标
void restoreBox(Detection& d, const LetterboxInfo& info);

}  // namespace trtdemo
