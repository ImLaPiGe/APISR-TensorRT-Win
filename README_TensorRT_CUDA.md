# APISR TensorRT (CUDA) 运行说明

本目录下的 `work.pyw` 使用 **NVIDIA TensorRT（CUDA）** 推理，NVIDIA 显卡专用（当前机器：NVIDIA CMP 40HX 8GB，驱动 610.52）。

- 支持模型：`4xGRL`（FP32 精确引擎）、`4xRRDB`（FP16 Tensor Core）、`2xRRDB`（FP16 Tensor Core）
- 引擎位置：`pretrained/trt/*.engine`；推理走 TensorRT Python API + cuda-python 运行库，不需要安装 PyTorch
- `4xDAT` 暂不支持（含动态分块注意力，未导出）
- 之前的 ONNX Runtime / DirectML 无 CUDA 方案已删除；`pretrained/onnx/` 仅作为重新构建 TensorRT 引擎的中间源文件保留

## 启动

- 双击 `APISR-Tool.bat`（带控制台，便于看报错）
- 或双击 `APISR-Tool-fast.bat`（无控制台窗口，pythonw 启动）
- 两者直接使用项目内独立 Python 运行时 `runtime\python\python.exe`（CPython 3.13.18 独立发行包，已内置 TensorRT 10.16 CUDA13 等全部依赖，约 2.8GB），完全位于项目目录内，**不依赖 anaconda / 系统 Python / conda 环境**，整个 `D:\4k\APISR-main` 文件夹可整体移动

## 项目内独立运行时（不依赖 anaconda）

`runtime\python\` 来自 [python-build-standalone](https://github.com/astral-sh/python-build-standalone) 的 `cpython-3.13.18+20261215-x86_64-pc-windows-msvc-install_only`，标准库、DLL 与依赖包都在该目录内（已加入 `.gitignore`，不随仓库提交）。

如运行时损坏，可重新下载该独立发行包解压为 `runtime\python`，再安装依赖：

```bat
runtime\python\python.exe -m pip install numpy==2.6.0 pillow opencv-python PyQt5 "tensorrt==10.16.1.11" cuda-python
```

（其他机器克隆仓库后同理：自备 Python 3.13 环境或独立发行包，安装上面这组依赖即可，不需要 conda。）

## 重新构建 TensorRT 引擎

TensorRT 引擎与显卡架构、TensorRT 版本绑定；换显卡或升级 TensorRT 后需要重建：

```bat
runtime\python\python.exe build_trt_engines.py
runtime\python\python.exe build_trt_engines.py 4xGRL   :: 只重建指定模型
```

| 模型 | 源 ONNX | 引擎 | 精度 | 优化/最大单边 | 构建耗时 |
| --- | --- | --- | --- | --- | --- |
| 4xGRL | `pretrained/onnx/4x_APISR_GRL_GAN_generator.onnx` | `pretrained/trt/4x_APISR_GRL_GAN_generator.engine` (18.7MB) | FP32 | 512 / 640 | ~100s |
| 4xRRDB | `pretrained/onnx/4x_APISR_RRDB_GAN_generator.onnx` | `pretrained/trt/4x_APISR_RRDB_GAN_generator.engine` (11.4MB) | FP16 | 512 / 640 | ~160s |
| 2xRRDB | `pretrained/onnx/2x_APISR_RRDB_GAN_generator.onnx` | `pretrained/trt/2x_APISR_RRDB_GAN_generator.engine` (11.4MB) | FP16 | 512 / 1024 | ~70s |

- `4xGRL` 用 FP32：TensorRT 下 GRL 的 FP16 引擎精度完全崩坏（输出与 FP32 相差 14dB PSNR），官方 README 也注明 GRL 的 fp16 推理有 bug。
- `4xRRDB` / `2xRRDB` 用 FP16：RRDB 结构在 Tensor Core 上稳定加速；与 FP32 对比 8-bit 输出 PSNR 57.9dB / 59.6dB，最大像素差 5/255 / 1/255（约 10% 像素有 1 级舍入差异）。
- `4xGRL` FP32 与官方 PyTorch/ONNX 结果一致：8-bit 输出 PSNR 94.6dB、最大像素差 1（仅舍入误差）。

## 实测耗时（本机：Ryzen 7 7700 / CMP 40HX 8GB，纯推理中位数，含 H2D/D2H）

| 模型 | 精度 | 256×256 | 500×500 | 640×480 | 最大块 | 占用显存 |
| --- | --- | --- | --- | --- | --- | --- |
| 4xGRL | FP32 | 0.11s | 0.41s | 0.50s | 640×640 0.67s | ~4.2GB |
| 4xRRDB | FP16 | 0.07s | 0.24s | 0.29s | 640×640 0.39s | ~2.8GB |
| 2xRRDB | FP16 | 0.02s | 0.06s | — | 1024×1024 0.26s | ~2.0GB |

对比之前方案（500×500 单块）：4xGRL DirectML 0.95s / CUDA PyTorch 0.80s / **TensorRT 0.41s**；4xRRDB 0.46s / 0.56s / **0.24s**；2xRRDB 0.12s / 0.14s / **0.06s**。整体提速约 2~2.5 倍，且 720×720 这种大块不再爆显存。

端到端（含引擎加载、读写 PNG、切块融合）：640×480 切块 4xGRL 1.15s、4xRRDB 0.85s；整体 400×300 4xGRL 0.24s、4xRRDB 0.15s、2xRRDB 0.05s。

## 显存与切块限制

- TensorRT 执行上下文按引擎最大尺寸（640/1024）预占显存，因此工具同一时间只保留一个已加载引擎；切换模型时会释放旧引擎（否则同时加载多个会超过 8GB，驱动回退系统内存，速度慢 3~6 倍）。
- 切块模式：4x 模型切片尺寸上限 640px，2xRRDB 上限 1024px（UI 默认 640 / 重叠 50）。
- 整体模式：4x 模型输入不超过 640×640、2xRRDB 不超过 1024×1024 时一次推理；超过会自动改用 640px / 重叠 50 的切块流程。
