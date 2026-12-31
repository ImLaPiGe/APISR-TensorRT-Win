# -*- coding: utf-8 -*-
"""
APISR 本地超分工具 (PyQt5 版) - Win10 风格界面
TensorRT 版本：使用 NVIDIA TensorRT (CUDA) 推理，NVIDIA 显卡专用。

- 引擎：pretrained/trt/*.engine（由 pretrained/onnx/*.onnx 通过 build_trt_engines.py 生成）
- 精度：4xGRL 用 FP32 引擎（官方模型 FP16 会出错）；4xRRDB / 2xRRDB 用 FP16 引擎（Tensor Core 加速）
- 推理走 TensorRT Python API + cuda-python 运行库，不依赖 PyTorch
- 切块超分与融合逻辑与原版一致
放置于 APISR 项目根目录（与 app.py 同级），用项目内独立运行时 runtime/python/python.exe 运行（见 APISR-Tool.bat），不依赖 conda。
"""
import os
import sys
import gc
import json
import time
import shutil
import tempfile

import cv2
import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QComboBox, QRadioButton,
    QButtonGroup, QSpinBox, QProgressBar, QFileDialog, QMessageBox,
    QGroupBox, QSplitter
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ============================================================================
# 模型配置：TensorRT 引擎路径、放大倍数、引擎支持的最大单边尺寸
# ============================================================================
MODEL_SPECS = {
    "4xGRL":  {"engine": "pretrained/trt/4x_APISR_GRL_GAN_generator.engine",  "scale": 4, "max_side": 640,  "precision": "FP32"},
    "4xRRDB": {"engine": "pretrained/trt/4x_APISR_RRDB_GAN_generator.engine", "scale": 4, "max_side": 640,  "precision": "FP16"},
    "2xRRDB": {"engine": "pretrained/trt/2x_APISR_RRDB_GAN_generator.engine", "scale": 2, "max_side": 1024, "precision": "FP16"},
}

# 整体超分遇到过大图片时，自动切块使用的参数
AUTO_TILE_SIZE = 640
AUTO_TILE_OVERLAP = 50


# ============================================================================
# 非 ASCII 路径安全的 OpenCV 读写
# ----------------------------------------------------------------------------
# Windows 上 cv2.imread / cv2.imwrite 走的是 ANSI 代码页而不是 UTF-8，
# 所以只要路径里含中文（或 ♪ 等非 ASCII 字符）就会出问题：
#     cv2.imread  -> 返回 None（报 can't open/read file）
#     cv2.imwrite -> 返回 True 但实际什么都没写（静默丢数据！）
# np.fromfile / ndarray.tofile 走 Python 的 Unicode 文件层，不受影响。
# ============================================================================
def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread 的中文路径安全版本。读不到返回 None。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_u(path, img, ext=None):
    """cv2.imwrite 的中文路径安全版本。写失败会抛异常，不静默丢数据。"""
    if ext is None:
        ext = os.path.splitext(path)[1] or '.png'
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError("cv2.imencode 失败，无法编码为 {}：{}".format(ext, path))
    buf.tofile(path)
    return True


# ============================================================================
# CUDA 设备与 TensorRT 引擎
# ============================================================================
def _cu(res):
    """检查 cuda-python 返回值：非 0 抛异常，返回其余结果。"""
    err = res[0]
    if int(err) != 0:
        try:
            msg = cudart.cudaGetErrorString(err)[1]
            if isinstance(msg, (bytes, bytearray)):
                msg = msg.decode("utf-8", "replace")
        except Exception:
            msg = str(err)
        raise RuntimeError("CUDA 调用失败：{}".format(msg))
    return res[1] if len(res) == 2 else None


def list_cuda_gpus():
    """返回 CUDA 设备列表：[{index, name, mem_mb, cc}]。失败时返回空列表。"""
    out = []
    try:
        err, count = cudart.cudaGetDeviceCount()
        if int(err) != 0:
            return out
        for i in range(int(count)):
            err, props = cudart.cudaGetDeviceProperties(i)
            if int(err) != 0:
                continue
            name = props.name
            if isinstance(name, (bytes, bytearray)):
                name = name.decode("utf-8", "replace")
            out.append({
                "index": i,
                "name": str(name),
                "mem_mb": props.totalGlobalMem / 1048576.0,
                "cc": "{}.{}".format(props.major, props.minor),
            })
    except Exception:
        return out
    return out


def available_devices():
    """返回 GUI 可选设备列表：[(label, kind, device_id)]。"""
    devs = []
    for g in list_cuda_gpus():
        devs.append(("GPU · {}（TensorRT）".format(g["name"]), "gpu", g["index"]))
    return devs


def format_exc(e):
    try:
        msg = str(e)
    except Exception:
        try:
            msg = repr(e)
        except Exception:
            msg = "未知错误"
    low = msg.lower()
    if ("out of memory" in low or "memory" in low and "cuda" in low
            or "outofmemory" in low or "allocation" in low):
        msg += "\n\n提示：多为显存不足。请减小切片尺寸，或关闭占用显存的程序后重试。"
    return msg


class TRTEngine:
    """一个已加载的 TensorRT 引擎（含执行上下文与 CUDA stream）。"""

    def __init__(self, model_name, engine_path, device_id=0):
        spec = MODEL_SPECS[model_name]
        self.model_name = model_name
        self.scale = spec["scale"]
        self.max_side = spec["max_side"]
        self.precision = spec["precision"]
        self.device_id = int(device_id)
        self.label = "GPU · TensorRT {}".format(self.precision)

        _cu(cudart.cudaSetDevice(self.device_id))
        with open(engine_path, "rb") as f:
            data = f.read()
        logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(
                "TensorRT 引擎反序列化失败：{}\n"
                "引擎与显卡架构 / TensorRT 版本绑定，请重新运行 build_trt_engines.py 生成引擎。".format(engine_path))
        self.context = self.engine.create_execution_context()
        self.in_name = None
        self.out_name = None
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.in_name = n
            else:
                self.out_name = n
        if self.in_name is None or self.out_name is None:
            raise RuntimeError("TensorRT 引擎缺少输入/输出张量：{}".format(engine_path))
        self.stream = _cu(cudart.cudaStreamCreate())

    def infer(self, tensor):
        """tensor: float32 连续数组 (1,3,H,W)，返回 float32 (1,3,H*s,W*s)。"""
        ctx = self.context
        ctx.set_input_shape(self.in_name, tuple(int(v) for v in tensor.shape))
        out_shape = tuple(ctx.get_tensor_shape(self.out_name))
        if any(d < 0 for d in out_shape):
            raise RuntimeError("TensorRT 无法推导输出尺寸：{}".format(out_shape))
        out = np.empty(out_shape, dtype=np.float32)

        d_in = _cu(cudart.cudaMalloc(tensor.nbytes))
        d_out = None
        try:
            d_out = _cu(cudart.cudaMalloc(out.nbytes))
            _cu(cudart.cudaMemcpyAsync(
                d_in, tensor.ctypes.data, tensor.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
            ctx.set_tensor_address(self.in_name, int(d_in))
            ctx.set_tensor_address(self.out_name, int(d_out))
            if not ctx.execute_async_v3(self.stream):
                raise RuntimeError("TensorRT 执行失败（execute_async_v3 返回 False）")
            _cu(cudart.cudaMemcpyAsync(
                out.ctypes.data, d_out, out.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
            _cu(cudart.cudaStreamSynchronize(self.stream))
        finally:
            if d_out is not None:
                cudart.cudaFree(d_out)
            cudart.cudaFree(d_in)
        return out

    def close(self):
        try:
            if getattr(self, "stream", None) is not None:
                cudart.cudaStreamDestroy(self.stream)
                self.stream = None
        except Exception:
            pass
        self.context = None
        self.engine = None
        self.runtime = None


_MODEL_CACHE = {}


def get_engine(model_name, device_id=0):
    """加载模型引擎。同一时间只保留一个已加载引擎：
    TensorRT 执行上下文会按引擎的最大输入尺寸预占显存（4x 约 4GB），
    同时加载多个模型会超出 8GB 显存导致驱动回退到系统内存、速度骤降。"""
    key = (model_name, int(device_id))
    if _MODEL_CACHE.get("key") == key and _MODEL_CACHE.get("engine") is not None:
        return _MODEL_CACHE["engine"]

    old = _MODEL_CACHE.pop("engine", None)
    _MODEL_CACHE.pop("key", None)
    if old is not None:
        old.close()
        del old
        gc.collect()

    spec = MODEL_SPECS[model_name]
    engine_path = os.path.join(BASE_DIR, spec["engine"])
    if not os.path.exists(engine_path):
        raise FileNotFoundError(
            "找不到 TensorRT 引擎：{}\n请运行 build_trt_engines.py 从 pretrained/onnx/ 生成引擎。".format(spec["engine"]))
    eng = TRTEngine(model_name, engine_path, device_id)
    _MODEL_CACHE["key"] = key
    _MODEL_CACHE["engine"] = eng
    return eng


def super_resolve(engine, img_bgr):
    """单张图像超分：BGR uint8 进，BGR uint8 出。
    输入尺寸自动补黑边到 4 的倍数（2xRRDB 等需要），输出裁回 scale 倍。"""
    h, w = img_bgr.shape[:2]
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4
    if pad_h or pad_w:
        img = cv2.copyMakeBorder(img_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        img = img_bgr

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]).astype(np.float32) / 255.0
    out = engine.infer(tensor)  # (1, 3, H*s, W*s), RGB, [0,1]
    out = out[0].transpose(1, 2, 0)
    out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    return out[:h * engine.scale, :w * engine.scale]


# ============================================================================
# 切片与合并函数（与原版一致）
# ============================================================================
def _tile_positions(total, size, step):
    """按步长给出不越界且不重复的起始坐标；图像小于切片时只取 0。"""
    if total <= size:
        return [0]
    pos = list(range(0, total - size, step))
    if not pos or pos[-1] != total - size:
        pos.append(total - size)
    return pos


def slice_image(image_path, slice_size, overlap, temp_dir):
    img = imread_u(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    h, w = img.shape[:2]
    step = slice_size - overlap
    if step <= 0:
        raise ValueError("重叠不能大于等于切片尺寸")
    os.makedirs(temp_dir, exist_ok=True)

    slices_info = []
    idx = 0
    for y_start in _tile_positions(h, slice_size, step):
        for x_start in _tile_positions(w, slice_size, step):
            x_end = min(x_start + slice_size, w)
            y_end = min(y_start + slice_size, h)

            tile = img[y_start:y_end, x_start:x_end]
            actual_h, actual_w = tile.shape[:2]
            if actual_h < slice_size or actual_w < slice_size:
                padded = cv2.copyMakeBorder(
                    tile, 0, slice_size - actual_h, 0, slice_size - actual_w,
                    cv2.BORDER_CONSTANT, value=[0, 0, 0]
                )
                tile = padded

            filename = f"slice_{idx:04d}.png"
            filepath = os.path.join(temp_dir, filename)
            imwrite_u(filepath, tile)

            slices_info.append({
                'index': idx,
                'filename': filename,
                'x': x_start,
                'y': y_start,
                'width': slice_size,
                'height': slice_size,
                'orig_width': actual_w,
                'orig_height': actual_h,
                'overlap_x': overlap if x_start > 0 else 0,
                'overlap_y': overlap if y_start > 0 else 0
            })
            idx += 1

    info = {
        'original_size': [w, h],
        'slice_size': slice_size,
        'overlap': overlap,
        'slices': slices_info
    }
    info_path = os.path.join(temp_dir, "slices_info.json")
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    return info


def merge_slices(temp_dir, info, scale):
    orig_w, orig_h = info['original_size']
    slice_size = info['slice_size']
    overlap = info['overlap']
    output_slice_size = slice_size * scale
    output_overlap = overlap * scale

    output_w = orig_w * scale
    output_h = orig_h * scale

    canvas = np.zeros((output_h, output_w, 3), dtype=np.float64)
    weight_map = np.zeros((output_h, output_w), dtype=np.float64)

    for sl in info['slices']:
        slice_path = os.path.join(temp_dir, sl['filename'])
        tile = imread_u(slice_path)
        if tile is None:
            continue
        if tile.shape[0] != output_slice_size or tile.shape[1] != output_slice_size:
            tile = cv2.resize(tile, (output_slice_size, output_slice_size))

        x_target = sl['x'] * scale
        y_target = sl['y'] * scale

        valid_w = sl['orig_width'] * scale
        valid_h = sl['orig_height'] * scale
        valid_w = min(valid_w, output_slice_size, output_w - x_target)
        valid_h = min(valid_h, output_slice_size, output_h - y_target)
        if valid_w <= 0 or valid_h <= 0:
            continue

        w_alpha = np.ones((valid_h, valid_w), dtype=np.float64)

        if x_target > 0 and sl['overlap_x'] > 0:
            left_blend = min(output_overlap, valid_w)
            for i in range(left_blend):
                w_alpha[:, i] = (i + 1) / (left_blend + 1)
        if x_target + valid_w < output_w:
            right_blend = min(output_overlap, valid_w)
            for i in range(right_blend):
                w_alpha[:, valid_w - 1 - i] = (i + 1) / (right_blend + 1)
        if y_target > 0 and sl['overlap_y'] > 0:
            top_blend = min(output_overlap, valid_h)
            for i in range(top_blend):
                w_alpha[i, :] *= (i + 1) / (top_blend + 1)
        if y_target + valid_h < output_h:
            bottom_blend = min(output_overlap, valid_h)
            for i in range(bottom_blend):
                w_alpha[valid_h - 1 - i, :] *= (i + 1) / (bottom_blend + 1)

        roi = tile[:valid_h, :valid_w].astype(np.float64)
        canvas[y_target:y_target + valid_h, x_target:x_target + valid_w] += roi * w_alpha[:, :, np.newaxis]
        weight_map[y_target:y_target + valid_h, x_target:x_target + valid_w] += w_alpha

    weight_map[weight_map == 0] = 1
    result = (canvas / weight_map[:, :, np.newaxis]).clip(0, 255)
    result = (result + 0.5).astype(np.uint8)
    return result


# ============================================================================
# 后台工作线程
# ============================================================================
class APISRWorker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(self, input_path, model_name, output_path,
                 mode, slice_size, overlap, kind, device_id):
        super().__init__()
        self.input_path = input_path
        self.model_name = model_name
        self.output_path = output_path
        self.mode = mode
        self.slice_size = slice_size
        self.overlap = overlap
        self.kind = kind
        self.device_id = device_id
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            self.status.emit("正在加载 TensorRT 引擎 {} ...".format(self.model_name))
            engine = get_engine(self.model_name, self.device_id)
            scale = engine.scale
            max_side = engine.max_side
            self.status.emit("引擎已加载（{}），开始处理...".format(engine.label))

            if self.mode == "whole":
                img = imread_u(self.input_path)
                if img is None:
                    raise FileNotFoundError("无法读取图片: {}".format(self.input_path))
                h, w = img.shape[:2]
                if h <= max_side and w <= max_side:
                    t0 = time.time()
                    result = super_resolve(engine, img)
                    if self._is_cancelled:
                        return
                    imwrite_u(self.output_path, result)
                    self.status.emit("完成，用时 {:.2f}s".format(time.time() - t0))
                    self.progress.emit(100)
                    self.finished.emit(result)
                    return
                # 图像超过引擎单次尺寸上限：自动切块处理
                self.status.emit("图像较大（{}×{}，单次上限 {}×{}），已自动切块处理...".format(
                    w, h, max_side, max_side))
                self._run_tiled(engine, AUTO_TILE_SIZE, AUTO_TILE_OVERLAP)
            else:
                self._run_tiled(engine, self.slice_size, self.overlap)

        except Exception as e:
            self.error.emit(format_exc(e))

    def _run_tiled(self, engine, slice_size, overlap):
        scale = engine.scale
        temp_dir = tempfile.mkdtemp(prefix="apisr_slices_")
        try:
            t_start = time.time()
            info = slice_image(self.input_path, slice_size, overlap, temp_dir)
            total = len(info['slices'])
            for i, sl in enumerate(info['slices']):
                if self._is_cancelled:
                    return
                slice_path = os.path.join(temp_dir, sl['filename'])
                tile = imread_u(slice_path)
                if tile is None:
                    raise FileNotFoundError("无法读取切片: {}".format(slice_path))
                sr_result = super_resolve(engine, tile)
                imwrite_u(slice_path, sr_result)
                self.progress.emit(int((i + 1) / total * 100))
                self.status.emit("切块超分 {}/{}（{:.1f}s）".format(i + 1, total, time.time() - t_start))

            if self._is_cancelled:
                return
            self.status.emit("正在融合切片...")
            merged = merge_slices(temp_dir, info, scale)
            if self._is_cancelled:
                return
            imwrite_u(self.output_path, merged)
            self.status.emit("完成，共 {} 块，用时 {:.2f}s".format(total, time.time() - t_start))
            self.finished.emit(merged)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================================
# PyQt 主窗口 - Win10 风格（浅色主题，清晰文字）
# ============================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("APISR 本地超分工具（TensorRT · CUDA GPU）")
        self.resize(1300, 800)
        self.setMinimumSize(1000, 600)
        icon_path = os.path.join(BASE_DIR, "像素图像放大应用图标设计_256x256.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.worker = None
        self._devices = []
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # 标题（黑色字体，Win10 风格）
        title = QLabel("APISR 图像超分辨率工具 (CVPR 2024)")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title.setStyleSheet("color: #202020; padding: 10px;")
        main_layout.addWidget(title)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # 左面板
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(12)

        # 输入图片
        group_input = QGroupBox("输入图片")
        input_layout = QHBoxLayout()
        self.input_line = QLineEdit()
        self.input_line.setReadOnly(True)
        input_btn = QPushButton("选择图片")
        input_btn.clicked.connect(self.select_input)
        input_layout.addWidget(self.input_line)
        input_layout.addWidget(input_btn)
        group_input.setLayout(input_layout)
        left_layout.addWidget(group_input)

        # 模型与设备
        group_model = QGroupBox("模型与运行设备")
        model_layout = QVBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(MODEL_SPECS.keys()))
        self.model_combo.setCurrentText("4xGRL")
        model_layout.addWidget(QLabel("预训练模型 (TensorRT 引擎):"))
        model_layout.addWidget(self.model_combo)
        self.model_note = QLabel()
        self.model_note.setStyleSheet("color: #606060;")
        model_layout.addWidget(self.model_note)

        model_layout.addWidget(QLabel("运行设备 (CUDA):"))
        self.device_combo = QComboBox()
        self._devices = available_devices()
        if self._devices:
            for label, kind, dev_id in self._devices:
                self.device_combo.addItem(label)
        else:
            self.device_combo.addItem("未检测到 CUDA 显卡")
        model_layout.addWidget(self.device_combo)
        group_model.setLayout(model_layout)
        left_layout.addWidget(group_model)

        # 处理模式
        group_mode = QGroupBox("处理模式")
        mode_layout = QVBoxLayout()
        self.mode_group = QButtonGroup()
        self.whole_radio = QRadioButton("整体超分")
        self.slice_radio = QRadioButton("切块超分")
        self.slice_radio.setChecked(True)
        self.mode_group.addButton(self.whole_radio)
        self.mode_group.addButton(self.slice_radio)
        mode_layout.addWidget(self.whole_radio)
        mode_layout.addWidget(self.slice_radio)

        param_layout = QHBoxLayout()
        param_layout.addWidget(QLabel("切片尺寸:"))
        self.slice_size_spin = QSpinBox()
        self.slice_size_spin.setRange(100, 1024)
        self.slice_size_spin.setValue(640)
        self.slice_size_spin.setSuffix(" px")
        param_layout.addWidget(self.slice_size_spin)
        param_layout.addWidget(QLabel("重叠:"))
        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 200)
        self.overlap_spin.setValue(50)
        self.overlap_spin.setSuffix(" px")
        param_layout.addWidget(self.overlap_spin)
        param_layout.addStretch()
        mode_layout.addLayout(param_layout)

        self.whole_radio.toggled.connect(self._on_mode_toggled)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        group_mode.setLayout(mode_layout)
        left_layout.addWidget(group_mode)

        # 输出设置
        group_output = QGroupBox("输出设置")
        output_layout = QHBoxLayout()
        self.output_line = QLineEdit()
        self.output_line.setReadOnly(True)
        output_btn = QPushButton("选择输出路径")
        output_btn.clicked.connect(self.select_output)
        output_layout.addWidget(self.output_line)
        output_layout.addWidget(output_btn)
        group_output.setLayout(output_layout)
        left_layout.addWidget(group_output)

        # 开始按钮（Win10 蓝色）
        self.start_btn = QPushButton("开始超分")
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #0078d7;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #106ebe;
            }
            QPushButton:pressed {
                background-color: #005a9e;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #666666;
            }
        """)
        self.start_btn.clicked.connect(self.start_processing)
        left_layout.addWidget(self.start_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        left_layout.addWidget(self.progress_bar)

        left_layout.addStretch()
        splitter.addWidget(left_panel)

        # 右面板预览
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.preview_label = QLabel("预览区")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("background-color: #f0f0f0; border: 1px solid #d0d0d0;")
        self.preview_label.setMinimumHeight(500)
        right_layout.addWidget(self.preview_label)
        splitter.addWidget(right_panel)

        self._on_mode_toggled()
        self._on_model_changed(self.model_combo.currentText())
        self.set_status("就绪")
        splitter.setSizes([400, 900])

    def set_status(self, text):
        dev_label = self.device_combo.currentText() if hasattr(self, "device_combo") else ""
        self.statusBar().showMessage("{} ｜ {}".format(text, dev_label) if dev_label else text)

    def _on_mode_toggled(self):
        is_slice = self.slice_radio.isChecked()
        self.slice_size_spin.setEnabled(is_slice)
        self.overlap_spin.setEnabled(is_slice)

    def _on_model_changed(self, model_name):
        spec = MODEL_SPECS.get(model_name)
        if not spec:
            self.model_note.setText("")
            return
        self.model_note.setText("{} 引擎，最大单块 {}×{} px".format(spec["precision"], spec["max_side"], spec["max_side"]))

    def select_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择输入图片", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if path:
            self.input_line.setText(path)
            base, ext = os.path.splitext(path)
            self.output_line.setText(f"{base}_SR{ext}")
            pix = QPixmap(path)
            if not pix.isNull():
                scaled = pix.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.preview_label.setPixmap(scaled)

    def select_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "保存输出图片", self.output_line.text() or "",
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;All Files (*)"
        )
        if path:
            self.output_line.setText(path)

    def start_processing(self):
        input_path = self.input_line.text()
        if not input_path or not os.path.exists(input_path):
            QMessageBox.warning(self, "错误", "请先选择有效的输入图片")
            return
        output_path = self.output_line.text()
        if not output_path:
            QMessageBox.warning(self, "错误", "请指定输出路径")
            return
        if not self._devices:
            QMessageBox.warning(self, "错误", "未检测到可用的 CUDA 显卡（本工具需要 NVIDIA 显卡）")
            return
        model_name = self.model_combo.currentText()
        mode = "slice" if self.slice_radio.isChecked() else "whole"
        slice_size = self.slice_size_spin.value()
        overlap = self.overlap_spin.value()
        if slice_size - overlap < 1:
            QMessageBox.warning(self, "错误", "重叠必须小于切片尺寸")
            return

        idx = self.device_combo.currentIndex()
        if idx < 0 or idx >= len(self._devices):
            QMessageBox.warning(self, "错误", "没有可用的运行设备")
            return
        _, kind, dev_id = self._devices[idx]

        spec = MODEL_SPECS[model_name]
        if mode == "slice" and slice_size > spec["max_side"]:
            QMessageBox.warning(
                self, "切片尺寸过大",
                "当前 {} 引擎最大支持 {}×{} 的输入块。\n请把切片尺寸减小到 {} px 以内。".format(
                    model_name, spec["max_side"], spec["max_side"], spec["max_side"]))
            return

        self.start_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.set_status("处理中...")

        self.worker = APISRWorker(input_path, model_name, output_path,
                                  mode, slice_size, overlap, kind, dev_id)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.status.connect(self.set_status)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.error.connect(self.on_worker_error)
        self.worker.start()

    def on_worker_finished(self, result_img):
        if result_img is not None and isinstance(result_img, np.ndarray):
            h, w, ch = result_img.shape
            bytes_per_line = ch * w
            rgb = np.ascontiguousarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)).copy()
            qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pix = QPixmap.fromImage(qimg)
            scaled = pix.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview_label.setPixmap(scaled)
            self.set_status("超分完成，已保存至 {}".format(self.output_line.text()))
        else:
            self.set_status("处理完成，但无图像返回")
        self.start_btn.setEnabled(True)

    def on_worker_error(self, err_msg):
        QMessageBox.critical(self, "错误", "处理失败:\n{}".format(err_msg))
        self.set_status("出错")
        self.start_btn.setEnabled(True)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        event.accept()


# ============================================================================
# 程序入口
# ============================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("WindowsVista")   # 强制使用 Win10 原生风格
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
