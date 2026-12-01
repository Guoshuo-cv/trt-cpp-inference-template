#!/usr/bin/env python3
"""把 YOLOv8/YOLO11 导成静态 shape 的 ONNX，给 C++ 侧构建 engine 用。

用法：
    python tools/export_onnx.py --weights yolov8n.pt --imgsz 640 --out models/yolov8n.onnx

注意：
1) 必须用 static=True（batch=1, 固定分辨率），否则 C++ 模板里的静态 buffer 假设不成立；
2) opset 建议 12（TensorRT 8.x/10.x 都能解析）；
3) 导出后输出形状是 [1, 4+nc, 8400]，正是 src/postprocess.cpp 里的 channel_first 分支
   —— 这就是我们做「新模型接推理模板」时第一个要确认的东西。
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="权重文件，如 yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out", default="models/yolov8n.onnx")
    ap.add_argument("--simplify", action="store_true", help="用 onnxsim 化简计算图")
    args = ap.parse_args()

    from ultralytics import YOLO

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    model = YOLO(args.weights)
    path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
        dynamic=False,   # 关键：静态 shape
        batch=1,
        half=False,      # FP16 交给 TensorRT 构建时处理
    )
    print("exported:", path)

    # 顺手把输出形状打印出来，方便和 C++ 里的 num_classes 对上
    try:
        import onnx
        m = onnx.load(path)
        for out in m.graph.output:
            dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
            print(f"  output '{out.name}': {dims}")
    except ImportError:
        print("  (安装 onnx 可打印输出维度)")

    if os.path.abspath(path) != os.path.abspath(args.out):
        os.replace(path, args.out)
        print("moved to:", args.out)


if __name__ == "__main__":
    main()
