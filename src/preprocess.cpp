#include "preprocess.h"

#include <algorithm>

namespace trtdemo {

cv::Mat letterboxImage(const cv::Mat& src, int dst_w, int dst_h, LetterboxInfo& info) {
    info.src_w = src.cols;
    info.src_h = src.rows;
    info.dst_w = dst_w;
    info.dst_h = dst_h;

    float scale = std::min(static_cast<float>(dst_w) / src.cols,
                           static_cast<float>(dst_h) / src.rows);
    int new_w = static_cast<int>(src.cols * scale);
    int new_h = static_cast<int>(src.rows * scale);

    cv::Mat resized;
    // 缩小用 AREA 更稳（避免混叠），放大用 LINEAR
    cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0,
               scale < 1.f ? cv::INTER_AREA : cv::INTER_LINEAR);

    int pad_w = dst_w - new_w;   // 注意：这里存的是「总共要补的像素」
    int pad_h = dst_h - new_h;
    int left = pad_w / 2;
    int top  = pad_h / 2;

    // 工业相机常见灰底，用 114 与 ultralytics 保持一致
    cv::Mat out;
    cv::copyMakeBorder(resized, out, top, pad_h - top, left, pad_w - left,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    info.scale = scale;
    info.pad_w = left;
    info.pad_h = top;
    return out;
}

void hwcToChwNormalizeCpu(const uint8_t* src, float* dst, int h, int w,
                          bool swap_rb, const float mean[3], const float std[3]) {
    const int plane = h * w;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint8_t* px = src + (y * w + x) * 3;
            // OpenCV 默认是 BGR；网络训练时一般用 RGB，所以要交换 0/2 通道
            int c0 = 0, c1 = 1, c2 = 2;
            if (swap_rb) { c0 = 2; c2 = 0; }
            float b = (px[c0] / 255.f - mean[2]) / std[2];
            float g = (px[c1] / 255.f - mean[1]) / std[1];
            float r = (px[c2] / 255.f - mean[0]) / std[0];
            dst[0 * plane + y * w + x] = r;
            dst[1 * plane + y * w + x] = g;
            dst[2 * plane + y * w + x] = b;
        }
    }
}

void restoreBox(Detection& d, const LetterboxInfo& info) {
    float x1 = (d.x1 - info.pad_w) / info.scale;
    float y1 = (d.y1 - info.pad_h) / info.scale;
    float x2 = (d.x2 - info.pad_w) / info.scale;
    float y2 = (d.y2 - info.pad_h) / info.scale;
    d.x1 = std::max(0.f, std::min(x1, static_cast<float>(info.src_w - 1)));
    d.y1 = std::max(0.f, std::min(y1, static_cast<float>(info.src_h - 1)));
    d.x2 = std::max(0.f, std::min(x2, static_cast<float>(info.src_w - 1)));
    d.y2 = std::max(0.f, std::min(y2, static_cast<float>(info.src_h - 1)));
}

}  // namespace trtdemo
