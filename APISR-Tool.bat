@echo off
chcp 65001 >nul
setlocal

set "ROOT=%~dp0"
set "PY=%ROOT%runtime\python\python.exe"

echo ============================================
echo   APISR 超分工具 - TensorRT (CUDA GPU) 启动器
echo ============================================

if not exist "%PY%" (
    echo 错误：找不到项目内独立 Python 运行时：%PY%
    echo 本项目使用 runtime\python 独立运行，不依赖 conda / anaconda。
    echo 若运行时缺失，请参考 README_TensorRT_CUDA.md 重新放置 portable Python 并安装依赖：
    echo     runtime\python\python.exe -m pip install numpy pillow opencv-python PyQt5 "tensorrt==10.16.1.11" cuda-python
    pause
    exit /b 1
)

cd /d "%ROOT%"
echo 正在启动 APISR 工具 ...
"%PY%" "%ROOT%work.pyw"
if errorlevel 1 pause
