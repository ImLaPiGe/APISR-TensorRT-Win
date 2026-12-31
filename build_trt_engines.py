# -*- coding: utf-8 -*-
"""
从 pretrained/onnx/*.onnx 重新生成 APISR 的 TensorRT 引擎（pretrained/trt/*.engine）。
TensorRT 引擎与显卡架构、TensorRT 版本绑定；换显卡或升级 TensorRT 后需要重跑本脚本。

用法（在项目根目录、使用项目内独立 Python）：
    runtime\\python\\python.exe build_trt_engines.py            # 构建全部 3 个引擎（约 5~7 分钟）
    runtime\\python\\python.exe build_trt_engines.py 4xGRL      # 只构建指定模型
"""
import os
import sys
import time

import tensorrt as trt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

# (模型名, onnx 源文件, 引擎输出, 优化尺寸, 最大单边, 是否 FP16)
ENGINE_JOBS = [
    ("4xGRL",  "pretrained/onnx/4x_APISR_GRL_GAN_generator.onnx",
     "pretrained/trt/4x_APISR_GRL_GAN_generator.engine",  512, 640,  False),
    ("4xRRDB", "pretrained/onnx/4x_APISR_RRDB_GAN_generator.onnx",
     "pretrained/trt/4x_APISR_RRDB_GAN_generator.engine", 512, 640,  True),
    ("2xRRDB", "pretrained/onnx/2x_APISR_RRDB_GAN_generator.onnx",
     "pretrained/trt/2x_APISR_RRDB_GAN_generator.engine", 512, 1024, True),
]


def build_engine(onnx_path, engine_path, opt_side, max_side, fp16):
    if not os.path.exists(onnx_path):
        raise FileNotFoundError("找不到 ONNX 源文件：{}".format(onnx_path))
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(None, "")
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 解析失败：{}\n{}".format(onnx_path, "\n".join(errs)))
    inp = network.get_input(0)
    cfg = builder.create_builder_config()
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, (1, 3, 64, 64), (1, 3, opt_side, opt_side), (1, 3, max_side, max_side))
    cfg.add_optimization_profile(profile)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, cfg)
    if serialized is None:
        raise RuntimeError("TensorRT 引擎构建失败：{}".format(onnx_path))
    data = bytes(serialized)
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(data)
    print("已生成 {}（{:.2f} MB，{:.1f}s，{}）".format(
        engine_path, len(data) / 1e6, time.time() - t0, "FP16" if fp16 else "FP32"), flush=True)


def main():
    wanted = set(sys.argv[1:])
    for name, onnx_path, engine_path, opt_side, max_side, fp16 in ENGINE_JOBS:
        if wanted and name not in wanted:
            continue
        print("构建 {} ...".format(name), flush=True)
        build_engine(onnx_path, engine_path, opt_side, max_side, fp16)
    print("全部完成。", flush=True)


if __name__ == "__main__":
    main()
