#!/usr/bin/env bash
# 一键构建。依赖：CUDA >= 11、TensorRT >= 8.6、OpenCV >= 4.x、cmake >= 3.16
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -z "${TENSORRT_ROOT}" ]; then
  # 常见安装位置，按需修改
  for p in /usr/local/TensorRT /usr/local/tensorrt /opt/TensorRT; do
    if [ -f "$p/include/NvInfer.h" ]; then export TENSORRT_ROOT="$p"; break; fi
  done
fi
echo "TENSORRT_ROOT=${TENSORRT_ROOT:-<未设置，将走系统默认路径>}"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  ${TENSORRT_ROOT:+-DTENSORRT_ROOT=$TENSORRT_ROOT}

cmake --build build -j"$(nproc)"
echo
echo "构建完成：$ROOT/build/trt_demo"
echo "试跑："
echo "  ./build/trt_demo --onnx models/yolov8n.onnx --image test.jpg --out result.jpg"
