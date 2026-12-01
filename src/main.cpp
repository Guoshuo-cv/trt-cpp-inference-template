#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "postprocess.h"
#include "preprocess.h"
#include "trt_engine.h"
#include "types.h"

// ---------------------------------------------------------------
// 命令行参数：能用 --key value，也能用 --flag 开关
// ---------------------------------------------------------------
struct Args {
    std::string engine = "models/yolov8n.engine";
    std::string onnx   = "";
    std::string image  = "";
    std::string out    = "result.jpg";
    std::string dump_input  = "";   // 把预处理结果 dump 成 bin，便于和 Python 对齐
    std::string dump_output = "";   // 把原始输出 dump 成 bin
    int    num_classes = 80;
    float  conf = 0.25f;
    float  iou  = 0.45f;
    int    repeat = 1;              // 测时循环次数
    bool   fp16 = true;
    bool   cpu_pre = false;         // 用 CPU 做 HWC->CHW
    bool   has_obj = false;         // v5 风格是否带 objectness
};

static void usage() {
    std::cout
        << "用法: trt_demo --image in.jpg [选项]\n"
        << "  --engine path     TensorRT engine 路径（不存在且有 --onnx 时会现场构建）\n"
        << "  --onnx path       用于构建 engine 的 onnx\n"
        << "  --image path      输入图片\n"
        << "  --out path        输出可视化图片\n"
        << "  --classes N       类别数（默认 80）\n"
        << "  --conf F          置信度阈值（默认 0.25）\n"
        << "  --iou F           NMS IoU 阈值（默认 0.45）\n"
        << "  --repeat N        推理循环次数，用于测时\n"
        << "  --fp32            构建 engine 时关闭 FP16\n"
        << "  --cpu-pre         预处理走 CPU（默认 GPU）\n"
        << "  --obj             YOLOv5 风格（输出带 objectness）\n"
        << "  --dump-input p    保存预处理后的 CHW float 到 p\n"
        << "  --dump-output p   保存网络原始输出 float 到 p\n";
}

static Args parseArgs(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const std::string& def) -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : def;
        };
        if (k == "--engine") a.engine = next(a.engine);
        else if (k == "--onnx") a.onnx = next(a.onnx);
        else if (k == "--image") a.image = next(a.image);
        else if (k == "--out") a.out = next(a.out);
        else if (k == "--classes") a.num_classes = std::stoi(next("80"));
        else if (k == "--conf") a.conf = std::stof(next("0.25"));
        else if (k == "--iou") a.iou = std::stof(next("0.45"));
        else if (k == "--repeat") a.repeat = std::max(1, std::stoi(next("1")));
        else if (k == "--fp32") a.fp16 = false;
        else if (k == "--cpu-pre") a.cpu_pre = true;
        else if (k == "--obj") a.has_obj = true;
        else if (k == "--dump-input") a.dump_input = next("");
        else if (k == "--dump-output") a.dump_output = next("");
        else if (k == "-h" || k == "--help") { usage(); std::exit(0); }
    }
    return a;
}

int main(int argc, char** argv) {
    Args args = parseArgs(argc, argv);
    if (args.image.empty()) { usage(); return 1; }

    // ---------- 1. 加载 engine ----------
    trtdemo::TrtEngine engine;
    if (!engine.load(args.engine, args.onnx, args.fp16)) {
        std::cerr << "engine 加载失败\n";
        return 1;
    }
    int net_w = engine.input_w();
    int net_h = engine.input_h();

    // ---------- 2. 读图 + letterbox ----------
    cv::Mat bgr = cv::imread(args.image, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "读图失败: " << args.image << "\n";
        return 1;
    }
    trtdemo::LetterboxInfo info;
    cv::Mat padded = trtdemo::letterboxImage(bgr, net_w, net_h, info);
    padded = padded.clone();  // 保证内存连续，CUDA 直接读

    // ---------- 3. HWC -> CHW（工业落地标准：yolov8 用 RGB、mean/std=0/255） ----------
    const float mean[3] = {0.f, 0.f, 0.f};
    const float stdv[3] = {1.f, 1.f, 1.f};
    std::vector<float> input(static_cast<size_t>(3) * net_h * net_w);
    float* dev_input = nullptr;  // GPU 路径下的显存输入，直接喂给 engine

    if (args.cpu_pre) {
        trtdemo::hwcToChwNormalizeCpu(padded.data, input.data(), net_h, net_w,
                                      true, mean, stdv);
    } else {
        // GPU 路径：uint8 图拷进显存，kernel 直接写出一块 CHW float，
        // 这块显存随后直接作为 engine 的输入，全程只有一次 H2D。
        // 真实产线里这一步应该和相机取图/解码挂在同一条 stream 上。
        uint8_t* dev_u8 = nullptr;
        size_t u8_bytes = static_cast<size_t>(3) * net_h * net_w;
        if (cudaMalloc(&dev_u8, u8_bytes) != cudaSuccess ||
            cudaMalloc(&dev_input, input.size() * sizeof(float)) != cudaSuccess) {
            std::cerr << "cudaMalloc 失败\n";
            return 1;
        }
        cudaMemcpy(dev_u8, padded.data, u8_bytes, cudaMemcpyHostToDevice);
        trtdemo::hwcToChwNormalizeGpu(dev_u8, dev_input, net_h, net_w, true, mean, stdv, 0);
        cudaFree(dev_u8);
    }

    if (!args.dump_input.empty()) {
        // dump 需要有 host 侧数据；GPU 路径就先拷回来一份
        if (!args.cpu_pre) {
            cudaMemcpy(input.data(), dev_input, input.size() * sizeof(float),
                       cudaMemcpyDeviceToHost);
        }
        std::ofstream f(args.dump_input, std::ios::binary);
        f.write(reinterpret_cast<const char*>(input.data()),
                static_cast<std::streamsize>(input.size() * sizeof(float)));
        std::cout << "[信息] 预处理结果已 dump 到 " << args.dump_input << "\n";
    }

    // ---------- 4. 推理 ----------
    std::vector<float> output;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < args.repeat; ++i) {
        bool ok = args.cpu_pre ? engine.infer(input.data(), output)
                               : engine.inferFromDevice(dev_input, output);
        if (!ok) {
            std::cerr << "推理失败\n";
            return 1;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / args.repeat;
    std::cout << "[信息] 纯推理平均耗时 " << ms << " ms/帧"
              << "  (约 " << (1000.0 / ms) << " FPS)\n";

    if (!args.dump_output.empty()) {
        std::ofstream f(args.dump_output, std::ios::binary);
        f.write(reinterpret_cast<const char*>(output.data()),
                static_cast<std::streamsize>(output.size() * sizeof(float)));
        std::cout << "[信息] 原始输出已 dump 到 " << args.dump_output << "\n";
    }

    // ---------- 5. 后处理 ----------
    trtdemo::DecodeParams dp;
    dp.num_classes = args.num_classes;
    dp.conf_thres = args.conf;
    dp.iou_thres = args.iou;
    dp.has_objectness = args.has_obj;
    dp.scale = info.scale;
    dp.pad_w = info.pad_w;
    dp.pad_h = info.pad_h;

    std::vector<trtdemo::Detection> dets =
        trtdemo::decodeYolo(output.data(), engine.output_dims(), dp);
    dets = trtdemo::nms(dets, args.iou);

    std::cout << "[信息] 检出 " << dets.size() << " 个目标\n";
    for (const auto& d : dets) {
        std::printf("  cls=%d score=%.3f box=[%.1f, %.1f, %.1f, %.1f]\n",
                    d.label, d.score, d.x1, d.y1, d.x2, d.y2);
    }

    // ---------- 6. 可视化 ----------
    for (const auto& d : dets) {
        cv::rectangle(bgr, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1)),
                      cv::Point(static_cast<int>(d.x2), static_cast<int>(d.y2)),
                      cv::Scalar(0, 255, 0), 2);
        char txt[64];
        std::snprintf(txt, sizeof(txt), "%d:%.2f", d.label, d.score);
        cv::putText(bgr, txt, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1) - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
    cv::imwrite(args.out, bgr);
    std::cout << "[信息] 结果已保存到 " << args.out << "\n";

    if (dev_input) cudaFree(dev_input);
    return 0;
}
