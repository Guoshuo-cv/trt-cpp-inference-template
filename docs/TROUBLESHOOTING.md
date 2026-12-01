# Python 对、C++ 不对？按这个顺序查

结论先行：**先对齐预处理，再对齐网络原始输出，最后才看后处理**。不要一上来就怀疑模型或 TensorRT。

---

## Step 0：确认你比较的是同一件事

常见误判——Python 里量的是"含读图、含 `wait` 的总耗时"，C++ 里量的是"纯 `enqueue` 时间"，然后得出"TensorRT 更快"或"C++ 更慢"的结论。

对齐的前提：同一张图、同一模型、同一个输入分辨率、同一个 batch。

---

## Step 1：预处理数值对不上（`max|diff| > 1e-5`）

按出错概率从高到低：

### 1.1 通道顺序（最高频）

- OpenCV `imread` 读出来是 **BGR**，PyTorch/ultralytics 训练用的是 **RGB**。
- `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` 漏写，或者 `hwcToChwNormalizeCpu` 的 `swap_rb` 传了 `false`。
- 现象：网络输出不是全错，而是置信度整体偏低、小目标漏检；因为通道错位不等于图像全毁。

自查：把 dump 出来的 CHW 数组按 `(3,H,W)` reshape，分别和 Python 的 RGB、BGR 两个版本比，看哪个更接近。

### 1.2 归一化方式

| 模型 | 常见设置 |
| --- | --- |
| YOLOv5 / YOLOv8 / YOLO11（ultralytics） | `x / 255.0`，直接归一化，mean=0, std=1 |
| 部分自训练模型 | ImageNet 统计量：mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] |

模板默认 `mean={0,0,0}, std={1,1,1}`，`main.cpp` 里改这两行即可。

### 1.3 插值方式与对齐

- 缩小用 `INTER_AREA`、放大用 `INTER_LINEAR` 和训练侧一致才对。
- **半像素问题**：自己写 CUDA bilinear kernel 时，坐标映射公式（`align_corners`、`half_pixel`）差一点，整体就偏一两个像素，小目标直接掉。这也是模板里 resize 坚持用 OpenCV、只用 kernel 做 `HWC→CHW` 的原因。

### 1.4 padding 值

ultralytics 用 114；有些自研方案用 0 或 128。必须和训练一致。

### 1.5 `Mat` 内存不连续

`crop`、`ROI`、`rowRange` 出来的 Mat 是**不连续**的（`step` 大于 `width*channels`），直接 `memcpy` 或丢给 CUDA 会读到垃圾。模板里 `padded = padded.clone()` 就是防这个。

---

## Step 2：网络原始输出对不上（`max|diff| > 1e-2`）

预处理过了还在对不上，问题在 engine 或输出解析。

### 2.1 FP16 / INT8 量化误差

- FP16 通常差 `1e-3` 量级，属于正常。
- INT8 差 `1e-2 ~ 1e-1` 很常见，**必须**看最终的漏检/过杀是否变差，而不是看数值。
- 排查：先用 `--fp32` 构建 engine 对比，如果 FP32 对得上、FP16 对不上 → 是精度问题不是逻辑问题。

### 2.2 多输出模型取错张量

YOLOv8 导出默认单输出；但分割/姿态模型是三个输出。模板只取第一个输出，换成分割模型要改成 `std::vector<nvinfer1::ITensor*>` 那一套。

### 2.3 输出布局判断反了

`src/postprocess.cpp` 里靠 `dim1 == 4+nc` 判断是否 channel-first。如果 `4+nc` 恰好等于 `num_anchors`（比如 nc=4、内置 640 输入 80×80+40×40+20×20=8400，一般不会撞），或者你传的 `--classes` 和模型真实类别数不一致，判断就会错。

**`--classes` 传错是最隐蔽的 bug**：解码不会报错，只是框全飘。

### 2.4 输入 shape 与构建时不同

engine 是静态 shape，构建时 640×640，运行时喂 320×320 的内存布局 → 输出全错但不报错。

---

## Step 3：后处理对不上

- 框整体偏移 → letterbox 的 `scale / pad_w / pad_h` 没带回原图坐标系。
- 框位置正确但 `y` 方向镜像 → 图像原点在左上还是左下（工业相机 SDK 偶尔上下翻转）。
- 结果数量差很多 → NMS 阈值不同（Python `torchvision.ops.nms` 默认按类别分开，`ultralytics` 的 `agnostic` 参数默认 `False`）。

---

## 一个实用的二分法

```bash
# A. 预处理走 CPU，排除 CUDA kernel 嫌疑
./build/trt_demo --cpu-pre --dump-input /tmp/in.bin ...

# B. 用 onnxruntime 直接喂 dump 出来的输入
python - <<'PY'
import numpy as np, onnxruntime as ort
x = np.fromfile('/tmp/in.bin', dtype=np.float32).reshape(1,3,640,640)
s = ort.InferenceSession('models/yolov8n.onnx', providers=['CPUExecutionProvider'])
print(s.run(None, {s.get_inputs()[0].name: x})[0].shape)
PY
```

- B 的输出和 C++ `--dump-output` 一致 → 预处理没问题，问题在你自己的后处理。
- B 的输出和 C++ 不一致 → 问题在 engine 构建（精度、shape）。

---

## 产线上的"不是 bug 的 bug"

面试常问：模型指标很好，上线漏检高。先别改模型，按顺序看：

1. **光照/工装**：反光、阴影、工件姿态变了，分布漂移远大于模型容量。
2. **相机参数**：曝光、增益、白平衡被人动过，输入分布直接变。
3. **预处理链路**：产线版本和训练脚本的预处理不一致（这个最常见）。
4. **阈值**：上线用的阈值和离线评估不是同一个点，PR 曲线要重新标。

模型永远是最后才怀疑的对象。
