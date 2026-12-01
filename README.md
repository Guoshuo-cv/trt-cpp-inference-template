# TensorRT C++ 推理模板（YOLO 检测 / 工业视觉向）

一个**最小但完整**的 TensorRT C++ 推理工程：读图 → letterbox 预处理（CPU / CUDA 两条路）→ engine 推理 → YOLO 解码 + NMS → 画框出图，另附 **Python 与 C++ 逐步对齐的校验脚本**。

面向的场景是工业缺陷检测落地：单输入单输出、静态 shape、单帧延迟优先。目标不是写一个大而全的框架，而是让你能**看懂、改得动、对得上**现成的产线推理代码。

## 为什么需要这份模板

算法工程师在面试和实际工作里被问得最多的不是模型结构，而是：

| 问题 | 本模板对应的位置 |
| --- | --- |
| 模型怎么从 PyTorch 跑到产线工控机 | `CMakeLists.txt` + `src/trt_engine.cpp` |
| 预处理到底在哪做，为什么通道老是对不上 | `src/preprocess.cpp` / `src/preprocess.cu` |
| Python 跑得对，C++ 结果掉点，怎么查 | `tools/verify_align.py`（分两步定位） |
| 图像内存怎么排布，为什么 `Mat` 会踩坑 | `letterboxImage` + `clone()` + CHW 转换 |
| 输出张量布局 `[1,4+nc,N]` 还是 `[1,N,4+nc]` | `src/postprocess.cpp` 自动判断 |
| 怎么测一帧到底多少毫秒 | `--repeat` 参数 |

## 目录结构

```
.
├── CMakeLists.txt
├── include/
│   ├── types.h            # Detection / LetterboxInfo
│   ├── trt_engine.h       # engine 封装：加载、构建、缓冲、推理
│   ├── preprocess.h
│   └── postprocess.h
├── src/
│   ├── main.cpp           # CLI 主流程
│   ├── trt_engine.cpp     # TensorRT 10.x / 8.x 双兼容
│   ├── preprocess.cpp     # letterbox + CPU 版 HWC->CHW
│   ├── preprocess.cu      # 融合 kernel：uint8 HWC -> float CHW 归一化
│   └── postprocess.cpp    # YOLO 解码 + 按类别 NMS
├── tools/
│   ├── export_onnx.py     # YOLOv8 -> 静态 shape ONNX
│   └── verify_align.py    # 预处理 / 网络输出两步对齐检查
├── scripts/
│   └── build.sh
└── docs/
    └── TROUBLESHOOTING.md # Python 与 C++ 结果不一致的排查清单
```

## 环境要求

- CUDA ≥ 11.x，cuDNN 非必需
- TensorRT ≥ 8.6（8.x 与 10.x 均已兼容，见 `NV_TENSORRT_MAJOR` 分支）
- OpenCV ≥ 4.x
- CMake ≥ 3.16，GCC ≥ 9

## 构建

```bash
export TENSORRT_ROOT=/usr/local/TensorRT   # 按你的实际路径改

bash scripts/build.sh
# 等价于：
# cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT=$TENSORRT_ROOT
# cmake --build build -j$(nproc)
```

找不到 TensorRT 时先确认 `NvInfer.h` 和 `libnvinfer.so` 的实际位置，CMake 报错信息里会打印它搜索过的路径。

## 跑通

```bash
# 1) 导模型（需要 ultralytics）
python tools/export_onnx.py --weights yolov8n.pt --imgsz 640 --out models/yolov8n.onnx

# 2) 首次运行会现场构建 engine 并缓存成 .engine，之后再跑就是秒开
./build/trt_demo \
    --onnx models/yolov8n.onnx \
    --engine models/yolov8n.engine \
    --image test.jpg \
    --out result.jpg \
    --classes 80 \
    --repeat 50

# 3) 换成自己的模型：只改 --classes，必要时看一眼输出维度
./build/trt_demo --engine models/defect.engine --image part.jpg --classes 3
```

输出示例：

```
[信息] 输入 images NCHW=1x3x640x640，输出维度 [1,84,8400]
[信息] 纯推理平均耗时 3.42 ms/帧  (约 292.4 FPS)
[信息] 检出 2 个目标
  cls=0 score=0.873 box=[121.4, 88.2, 306.7, 402.1]
```

## 关键参数

| 参数 | 说明 |
| --- | --- |
| `--engine` / `--onnx` | engine 不存在时用 onnx 现场构建并落盘缓存 |
| `--classes` | 类别数，必须与模型一致，否则解码会错位 |
| `--conf` / `--iou` | 置信度与 NMS 阈值 |
| `--repeat` | 推理循环次数，用于测平均延迟（不含读图与预处理） |
| `--cpu-pre` | 预处理走 CPU，方便和 Python 逐字节对齐 |
| `--obj` | YOLOv5 风格输出（带 objectness），默认不带 |
| `--dump-input` / `--dump-output` | 导出预处理结果 / 网络原始输出，供 Python 校验 |
| `--fp32` | 构建 engine 时关闭 FP16 |

## Python ↔ C++ 对齐（重点）

这是把模型搬到 C++ 时最容易翻车的地方。模板给了两步定位法：

```bash
# C++ 侧 dump
./build/trt_demo --image test.jpg --onnx models/yolov8n.onnx \
    --dump-input /tmp/in.bin --dump-output /tmp/out.bin --cpu-pre

# Python 侧比对
python tools/verify_align.py --image test.jpg \
    --cpp-input /tmp/in.bin --cpp-output /tmp/out.bin \
    --onnx models/yolov8n.onnx --imgsz 640
```

- **step 1 预处理对不上** → 99% 是这几个：`BGR/RGB` 没转、`mean/std` 不一致（yolov8 是 0/1，v5 是 0.485 那套）、`INTER_LINEAR` vs `INTER_AREA`、padding 值不是 114。
- **step 2 网络输出对不上** → 通常是：engine 用了 FP16/INT8（量化误差本来就有）、输出取了多个输出里的错误一个、输入 shape 与构建时不一致。

更细的排查步骤见 [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)。

## 设计取舍

1. **只支持单输入单输出、静态 shape**。工业缺陷检测绝大多数是单图推理；动态 batch 会让 buffer 管理复杂很多，等真有吞吐需求再加。
2. **解码里做了布局自适应**。`[1,4+nc,N]` 和 `[1,N,4+nc]` 都能解，省得换个导出脚本就崩。
3. **预处理默认走 CUDA**（`src/preprocess.cu`），但 fusion 只做 `HWC uint8 → CHW float`，resize 仍交给 OpenCV。原因：自己写 bilinear 插值很容易和训练侧差半个像素，反而制造对齐问题。
4. **NMS 按类别分组**。工业场景不同类别的框允许重叠，class-agnostic NMS 会误杀。

## 进一步优化（产线方向）

- **多流并行**：`cudaStream_t` 每路一个 context，采集/预处理/推理/后处理流水化；注意 `IExecutionContext` 不是线程安全的，要每线程一个。
- **INT8 量化**：`IInt8EntropyCalibrator2`，校准集用产线真实 NG/OK 混合图，量化后必须重跑 `verify_align.py` 看掉点。
- **零拷贝**：相机 SDK 出图直接 cudaHostAlloc 到 pinned memory，省掉一次可页内存拷贝。
- **异常兜底**：空图、全黑、曝光异常、engine 推理失败，必须有确定的降级输出，不能崩也不能乱报 NG。

## License

MIT
