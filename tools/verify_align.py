#!/usr/bin/env python3
"""Python vs C++ 推理对齐检查器。

这是工业落地里最常出问题、也最常被面试问到的环节：
同一个模型，PyTorch/ONNXRuntime 跑得好好的，搬到 C++ TensorRT 结果就掉了。

本脚本用 C++ 侧 dump 出来的两个 bin 逐步定位差异：
    step 1  比较预处理结果   -> 定位 letterbox / 通道顺序 / 归一化
    step 2  比较网络原始输出 -> 定位 engine 精度(FP16/INT8) / 输入布局 / 维度顺序

用法：
    # C++ 侧先 dump
    ./build/trt_demo --image test.jpg --onnx models/yolov8n.onnx \\
        --dump-input /tmp/in.bin --dump-output /tmp/out.bin

    # Python 侧对齐
    python tools/verify_align.py --image test.jpg \\
        --cpp-input /tmp/in.bin --cpp-output /tmp/out.bin \\
        --onnx models/yolov8n.onnx --imgsz 640
"""
import argparse
import sys

import numpy as np


def letterbox(img, dst_w, dst_h, color=(114, 114, 114)):
    """与 src/preprocess.cpp 的 letterboxImage 完全对应（OpenCV BGR 输入）。"""
    import cv2
    h, w = img.shape[:2]
    scale = min(dst_w / w, dst_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    pad_w, pad_h = dst_w - new_w, dst_h - new_h
    left, top = pad_w // 2, pad_h // 2
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                             cv2.BORDER_CONSTANT, value=color)
    return out, scale, left, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--cpp-input", required=True)
    ap.add_argument("--cpp-output", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", type=int, default=80)
    ap.add_argument("--tol-pre", type=float, default=1e-5,
                    help="预处理允许的最大绝对误差")
    ap.add_argument("--tol-out", type=float, default=1e-2,
                    help="网络输出允许的最大绝对误差（FP16 可适当放宽）")
    args = ap.parse_args()

    import cv2
    import onnxruntime as ort

    # ---------------- step 1：预处理 ----------------
    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"[FAIL] 读不到图 {args.image}")
        return 1
    padded, _, _, _ = letterbox(bgr, args.imgsz, args.imgsz)

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ref_in = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])  # 1,3,H,W

    cpp_in = np.fromfile(args.cpp_input, dtype=np.float32)
    if cpp_in.size != ref_in.size:
        print(f"[FAIL] 预处理元素数不一致: cpp={cpp_in.size} ref={ref_in.size}")
        return 1
    cpp_in = cpp_in.reshape(ref_in.shape)
    d = np.abs(cpp_in - ref_in)
    print(f"[step1] 预处理 max|diff|={d.max():.6e}  mean={d.mean():.6e}")
    if d.max() > args.tol_pre:
        print("        ^ 超过阈值，检查：通道顺序(BGR/RGB)、mean/std、插值方式、padding 值")
        return 1

    # ---------------- step 2：网络原始输出 ----------------
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: ref_in})[0]

    cpp_out = np.fromfile(args.cpp_output, dtype=np.float32)
    print(f"[step2] onnx out shape={out.shape}  cpp out size={cpp_out.size}")
    if cpp_out.size != out.size:
        print("[FAIL] 输出元素数不一致：engine 的输出维度/shape 与 onnx 不符")
        return 1
    cpp_out = cpp_out.reshape(out.shape)
    d2 = np.abs(cpp_out - out)
    print(f"        网络输出 max|diff|={d2.max():.6e}  mean={d2.mean():.6e}")
    if d2.max() > args.tol_out:
        print("        ^ 超过阈值，常见原因：")
        print("          - engine 用了 FP16/INT8（量化误差，通常 1e-3~1e-1）")
        print("          - dump_input 用 CPU 预处理、但 engine 构建时 input shape 不同")
        print("          - 输出张量取了多个输出中的错误一个")
        return 1

    print("\n[OK] 预处理与网络输出都在容差内，C++ 与 Python 对齐。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
