#include "trt_engine.h"

#include <NvOnnxParser.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

namespace trtdemo {

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::fprintf(stderr, "[TRT] %s\n", msg ? msg : "");
    }
}

namespace {

bool fileExists(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

std::string readBinary(const std::string& path, std::vector<char>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "无法打开文件: " + path;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (out.empty()) return "文件为空: " + path;
    return "";
}

void writeBinary(const std::string& path, const void* data, size_t size) {
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
}

}  // namespace

TrtEngine::~TrtEngine() {
    if (dev_in_)  cudaFree(dev_in_);
    if (dev_out_) cudaFree(dev_out_);
    if (owned_stream_ && stream_) cudaStreamDestroy(stream_);
    // unique_ptr 自动释放 context_/engine_/runtime_，
    // 注意销毁顺序：context 必须在 engine 之前，成员声明顺序已保证。
}

bool TrtEngine::load(const std::string& engine_path,
                     const std::string& onnx_path,
                     bool fp16) {
    if (!engine_path.empty() && fileExists(engine_path)) {
        if (!deserializeEngine(engine_path)) return false;
    } else {
        if (onnx_path.empty()) {
            std::cerr << "[错误] engine 不存在且未提供 onnx: " << engine_path << "\n";
            return false;
        }
        if (!buildEngineFromOnnx(onnx_path, fp16)) return false;
        // 构建完顺手把 engine 落盘，下次直接反序列化，省几十秒
        std::vector<char> blob;
        nvinfer1::IHostMemory* mem = engine_->serialize();
        if (mem) {
            writeBinary(engine_path, mem->data(), mem->size());
            delete mem;
            std::cout << "[信息] engine 已缓存到 " << engine_path << "\n";
        }
    }

    if (!allocateBuffers()) return false;
    return true;
}

bool TrtEngine::buildEngineFromOnnx(const std::string& onnx_path, bool fp16) {
    std::cout << "[信息] 从 ONNX 构建 engine: " << onnx_path << "\n";

    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(logger_);
#if NV_TENSORRT_MAJOR >= 10
    nvinfer1::IBuilderConfig* config = builder->createBuilderConfig();
    nvinfer1::INetworkDefinition* network =
        builder->createNetworkV2(1U << static_cast<uint32_t>(
            nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
#else
    nvinfer1::IBuilderConfig* config = builder->createBuilderConfig();
    nvinfer1::INetworkDefinition* network = builder->createNetworkV2(1U);
#endif

    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, logger_);
    bool ok = parser->parseFromFile(
        onnx_path.c_str(),
        static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));
    if (!ok) {
        std::cerr << "[错误] ONNX 解析失败\n";
        delete parser; delete network; delete config; delete builder;
        return false;
    }

    if (fp16 && builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }
    // 显存池上限，防止在工控机上吃掉整张卡；按需调整
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

    nvinfer1::IHostMemory* plan = builder->buildSerializedNetwork(*network, *config);
    if (!plan) {
        std::cerr << "[错误] 序列化网络构建失败\n";
        delete parser; delete network; delete config; delete builder;
        return false;
    }

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(plan->data(), plan->size()));

    delete plan;
    delete parser;
    delete network;
    delete config;
    delete builder;

    if (!engine_) {
        std::cerr << "[错误] engine 反序列化失败\n";
        return false;
    }
    return true;
}

bool TrtEngine::deserializeEngine(const std::string& engine_path) {
    std::vector<char> blob;
    std::string err = readBinary(engine_path, blob);
    if (!err.empty()) { std::cerr << "[错误] " << err << "\n"; return false; }

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) { std::cerr << "[错误] engine 反序列化失败\n"; return false; }
    return true;
}

bool TrtEngine::allocateBuffers() {
    context_.reset(engine_->createExecutionContext());
    if (!context_) { std::cerr << "[错误] 创建 context 失败\n"; return false; }

    // ---- 取输入 / 输出张量信息：兼容 TRT 8.x 与 10.x ----
#if NV_TENSORRT_MAJOR >= 10
    int nb = engine_->getNbIOTensors();
    for (int i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
        nvinfer1::Dims dims = engine_->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
            if (dims.nbDims != 4) {
                std::cerr << "[错误] 仅支持 4 维输入(NCHW)，当前 nbDims=" << dims.nbDims << "\n";
                return false;
            }
            in_c_ = dims.d[1]; in_h_ = dims.d[2]; in_w_ = dims.d[3];
        } else {
            output_name_ = name;
            out_dims_.clear();
            for (int d = 0; d < dims.nbDims; ++d) out_dims_.push_back(dims.d[d]);
        }
    }
#else
    int nb = engine_->getNbBindings();
    for (int i = 0; i < nb; ++i) {
        nvinfer1::Dims dims = engine_->getBindingDimensions(i);
        if (engine_->bindingIsInput(i)) {
            input_name_ = engine_->getBindingName(i);
            if (dims.nbDims != 4) { std::cerr << "[错误] 仅支持 4 维输入\n"; return false; }
            in_c_ = dims.d[1]; in_h_ = dims.d[2]; in_w_ = dims.d[3];
        } else {
            output_name_ = engine_->getBindingName(i);
            out_dims_.clear();
            for (int d = 0; d < dims.nbDims; ++d) out_dims_.push_back(dims.d[d]);
        }
    }
#endif

    if (input_name_.empty() || output_name_.empty()) {
        std::cerr << "[错误] 未找到输入或输出张量\n";
        return false;
    }

    in_size_ = static_cast<size_t>(in_c_) * in_h_ * in_w_;
    out_size_ = 1;
    for (int d : out_dims_) out_size_ *= static_cast<size_t>(d);

    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        std::cerr << "[错误] cudaStreamCreate 失败\n";
        return false;
    }
    owned_stream_ = true;

    if (cudaMalloc(&dev_in_, in_size_ * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dev_out_, out_size_ * sizeof(float)) != cudaSuccess) {
        std::cerr << "[错误] cudaMalloc 失败（显存不足？）\n";
        return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    context_->setTensorAddress(input_name_.c_str(), dev_in_);
    context_->setTensorAddress(output_name_.c_str(), dev_out_);
#endif

    std::cout << "[信息] 输入 " << input_name_ << " NCHW=1x" << in_c_ << "x" << in_h_
              << "x" << in_w_ << "，输出维度 [";
    for (size_t i = 0; i < out_dims_.size(); ++i)
        std::cout << out_dims_[i] << (i + 1 < out_dims_.size() ? "," : "");
    std::cout << "]\n";
    return true;
}

bool TrtEngine::inferFromDevice(const void* device_input, std::vector<float>& output_host) {
    if (!context_ || !device_input) return false;

#if NV_TENSORRT_MAJOR >= 10
    // 临时把输入地址指向调用方的显存，跑完再指回去，避免影响后续 infer()
    context_->setTensorAddress(input_name_.c_str(), const_cast<void*>(device_input));
    bool ok = context_->enqueueV3(stream_);
    context_->setTensorAddress(input_name_.c_str(), dev_in_);
    if (!ok) {
        std::cerr << "[错误] enqueueV3 执行失败\n";
        return false;
    }
#else
    void* bindings[2] = {const_cast<void*>(device_input), dev_out_};
    if (!context_->enqueueV2(bindings, stream_, nullptr)) {
        std::cerr << "[错误] enqueueV2 执行失败\n";
        return false;
    }
#endif

    output_host.resize(out_size_);
    if (cudaMemcpyAsync(output_host.data(), dev_out_, out_size_ * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        std::cerr << "[错误] 输出 D2H 失败\n";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        std::cerr << "[错误] stream 同步失败\n";
        return false;
    }
    return true;
}

bool TrtEngine::infer(const float* input_host, std::vector<float>& output_host) {
    if (!context_ || !input_host) return false;

    // H2D：输入已经归一化为 CHW float，直接整块拷贝
    if (cudaMemcpyAsync(dev_in_, input_host, in_size_ * sizeof(float),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        std::cerr << "[错误] 输入 H2D 失败\n";
        return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    if (!context_->enqueueV3(stream_)) {
        std::cerr << "[错误] enqueueV3 执行失败\n";
        return false;
    }
#else
    void* bindings[2] = {dev_in_, dev_out_};
    if (!context_->enqueueV2(bindings, stream_, nullptr)) {
        std::cerr << "[错误] enqueueV2 执行失败\n";
        return false;
    }
#endif

    // D2H：把输出整块拷回 host
    output_host.resize(out_size_);
    if (cudaMemcpyAsync(output_host.data(), dev_out_, out_size_ * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        std::cerr << "[错误] 输出 D2H 失败\n";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        std::cerr << "[错误] stream 同步失败\n";
        return false;
    }
    return true;
}

}  // namespace trtdemo
