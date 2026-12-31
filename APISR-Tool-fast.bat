@echo off
setlocal

set "ROOT=%~dp0"
set "PYW=%ROOT%.venv\Scripts\pythonw.exe"

if not exist "%PYW%" (
    echo 错误：找不到 %PYW%
    echo 请先在本目录创建 .venv（见 APISR-Tool.bat 内的安装命令）。
    pause
    exit /b 1
)

cd /d "%ROOT%"
:: 使用 pythonw 启动，不显示控制台
start "" "%PYW%" "%ROOT%work.pyw"
