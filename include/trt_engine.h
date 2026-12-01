#pragma once

#include <cuda_runtime_api.h>
#include <NvInfer.h>

#include <memory>
#include <string>
#include <vector>

namespace trtdemo {

// TensorRT 日志：只把 WARNING 及以上打到 stderr，避免刷屏。
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

// 一个极简的 TensorRT 推理封装，只做三件事：
// 1) 从 .engine 反序列化（若给的是 .onnx，则现场构建并序列化缓存）
// 2) 管理 host/device 缓冲与 stream
// 3) 执行一次同步推理
//
// 设计上刻意只支持「单输入单输出」和静态 shape，覆盖工业缺陷检测 90% 的
// 单图推理场景；多输出 / 动态 shape 的扩展点在 .cpp 中已标注 TODO。
class TrtEngine {
public:
    TrtEngine() = default;
    ~TrtEngine();

    // onnx_path 为空时不构建，只加载 engine_path。
    // fp16 只在从 onnx 构建时生效。
    bool load(const std::string& engine_path,
              const std::string& onnx_path = "",
              bool fp16 = true);

    // 同步执行一次推理。输入是已经预处理好的 float 数据（CHW 连续排布）。
    bool infer(const float* input_host, std::vector<float>& output_host);

    // GPU 侧直通推理：调用方自己在显存里准备好 CHW float 输入，
    // 省掉一次 H2D 拷贝（产线上应该走这条路径）。
    bool inferFromDevice(const void* device_input, std::vector<float>& output_host);

    // 网络输入尺寸（NCHW）
    int input_w() const { return in_w_; }
    int input_h() const { return in_h_; }
    int input_c() const { return in_c_; }
    // 输出张量元素个数与维度
    const std::vector<int>& output_dims() const { return out_dims_; }
    size_t output_size() const { return out_size_; }

private:
    bool buildEngineFromOnnx(const std::string& onnx_path, bool fp16);
    bool deserializeEngine(const std::string& engine_path);
    bool allocateBuffers();

    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime>        runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine>     engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    // 单输入单输出的张量名（TensorRT 10 用 name，8.x 用 binding index）
    std::string input_name_;
    std::string output_name_;

    int in_c_{0}, in_h_{0}, in_w_{0};
    std::vector<int> out_dims_;
    size_t in_size_{0};
    size_t out_size_{0};

    void*  dev_in_{nullptr};
    void*  dev_out_{nullptr};
    cudaStream_t stream_{nullptr};
    bool   owned_stream_{false};
};

}  // namespace trtdemo
