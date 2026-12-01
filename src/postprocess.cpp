#include "postprocess.h"

#include <algorithm>
#include <cmath>

namespace trtdemo {

float iou(const Detection& a, const Detection& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    float w = std::max(0.f, x2 - x1);
    float h = std::max(0.f, y2 - y1);
    float inter = w * h;
    float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

std::vector<Detection> decodeYolo(const float* out,
                                  const std::vector<int>& out_dims,
                                  const DecodeParams& p) {
    std::vector<Detection> dets;
    if (!out || out_dims.size() < 3) return dets;

    int nc_total = 4 + p.num_classes + (p.has_objectness ? 1 : 0);
    int dim1 = out_dims[1];
    int dim2 = out_dims[2];

    // 判断布局：v8 导出默认是 [1, 4+nc, N]（通道在前）；
    // 有些自训练/量化版本会导出 [1, N, 4+nc]。
    bool channel_first = (dim1 == nc_total);
    int num_anchors = channel_first ? dim2 : dim1;

    auto at = [&](int c, int i) -> float {
        // channel_first: index = c * num_anchors + i
        // anchor_first : index = i * nc_total + c
        return channel_first ? out[c * num_anchors + i] : out[i * nc_total + c];
    };

    for (int i = 0; i < num_anchors; ++i) {
        float cx = at(0, i);
        float cy = at(1, i);
        float w  = at(2, i);
        float h  = at(3, i);

        float obj = 1.f;
        int cls_off = 4;
        if (p.has_objectness) {
            obj = at(4, i);
            cls_off = 5;
        }
        if (obj < p.conf_thres) continue;

        int best = -1;
        float best_s = 0.f;
        for (int c = 0; c < p.num_classes; ++c) {
            float s = at(cls_off + c, i);
            if (s > best_s) { best_s = s; best = c; }
        }
        float score = best_s * obj;
        if (best < 0 || score < p.conf_thres) continue;

        Detection d;
        // cxcywh（letterbox 像素坐标）-> xyxy，再映射回原图
        d.x1 = (cx - w * 0.5f - p.pad_w) / p.scale;
        d.y1 = (cy - h * 0.5f - p.pad_h) / p.scale;
        d.x2 = (cx + w * 0.5f - p.pad_w) / p.scale;
        d.y2 = (cy + h * 0.5f - p.pad_h) / p.scale;
        d.label = best;
        d.score = score;
        dets.push_back(d);
    }
    return dets;
}

std::vector<Detection> nms(std::vector<Detection> dets, float iou_thres) {
    std::vector<Detection> keep;
    // 按类别分组做 NMS：工业场景不同类别的框允许重叠
    for (int cls = 0; cls < 1000; ++cls) {
        std::vector<Detection> sub;
        for (const auto& d : dets)
            if (d.label == cls) sub.push_back(d);
        if (sub.empty()) continue;

        std::sort(sub.begin(), sub.end(),
                  [](const Detection& a, const Detection& b) { return a.score > b.score; });

        while (!sub.empty()) {
            Detection best = sub.front();
            keep.push_back(best);
            sub.erase(sub.begin());
            for (auto it = sub.begin(); it != sub.end();) {
                if (iou(best, *it) > iou_thres) it = sub.erase(it);
                else ++it;
            }
        }
    }
    std::sort(keep.begin(), keep.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    return keep;
}

}  // namespace trtdemo
