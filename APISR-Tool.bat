@echo off
chcp 65001 >nul
setlocal

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

echo ============================================
echo   APISR 超分工具 - TensorRT (CUDA GPU) 启动器
echo ============================================

if not exist "%PY%" (
    echo 错误：找不到项目虚拟环境：%PY%
    echo 请先在本目录创建 .venv 并安装依赖：
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install numpy pillow opencv-python PyQt5 tensorrt cuda-python
    pause
    exit /b 1
)

cd /d "%ROOT%"
echo 正在启动 APISR 工具 ...
"%PY%" "%ROOT%work.pyw"
if errorlevel 1 pause
