#pragma once

#include <vector>

#include "types.h"

namespace trtdemo {

// YOLOv8 输出解析参数
struct DecodeParams {
    int num_classes{80};
    float conf_thres{0.25f};
    float iou_thres{0.45f};
    bool  has_objectness{false};  // v5 风格为 true，v8/v11 为 false
    float scale{1.f};             // letterbox 缩放系数
    int   pad_w{0};
    int   pad_h{0};
};

// 解析 [1, 4+nc, N]（v8 默认，含转置）或 [1, N, 4+nc] 的输出。
// 通过 out_dims 自动判断布局，返回原图坐标系的框。
std::vector<Detection> decodeYolo(const float* out,
                                  const std::vector<int>& out_dims,
                                  const DecodeParams& p);

// 纯 NMS（按类别分组），输入输出均为原图坐标。
std::vector<Detection> nms(std::vector<Detection> dets, float iou_thres);

float iou(const Detection& a, const Detection& b);

}  // namespace trtdemo
