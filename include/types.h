#pragma once

#include <string>
#include <vector>

namespace trtdemo {

// 一条检测结果。坐标统一为「原图像素坐标系」。
struct Detection {
    float x1{0.f};      // 左上角 x
    float y1{0.f};      // 左上角 y
    float x2{0.f};      // 右下角 x
    float y2{0.f};      // 右下角 y
    int   label{-1};    // 类别 id
    float score{0.f};   // 置信度
};

// letterbox 之后需要把网络输出映射回原图，因此保留缩放与填充信息。
struct LetterboxInfo {
    float scale{1.f};   // 原图 -> 网络输入 的等比缩放系数
    int   pad_w{0};     // 左侧填充像素数
    int   pad_h{0};     // 顶部填充像素数
    int   src_w{0};     // 原图宽
    int   src_h{0};     // 原图高
    int   dst_w{0};     // 网络输入宽
    int   dst_h{0};     // 网络输入高
};

}  // namespace trtdemo
