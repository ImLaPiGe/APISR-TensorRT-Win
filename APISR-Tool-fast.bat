@echo off
setlocal

set "ROOT=%~dp0"
set "PYW=%ROOT%runtime\python\pythonw.exe"

if not exist "%PYW%" (
    echo 错误：找不到 %PYW%
    echo 请参考 README_TensorRT_CUDA.md 确认项目内 runtime\python 独立运行时完整。
    pause
    exit /b 1
)

cd /d "%ROOT%"
:: 使用 pythonw 启动，不显示控制台
start "" "%PYW%" "%ROOT%work.pyw"
