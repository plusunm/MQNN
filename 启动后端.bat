@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "PORT=8765"

echo ========================================
echo   MQNN Agent OS v1 — 启动后端
echo ========================================
echo.

call :KillOld

echo [2/4] 检查 Python 依赖...
python -c "import fastapi, uvicorn, yaml, numpy; print('       基础依赖 OK')" 2>nul
if errorlevel 1 (
    echo       安装基础依赖...
    python -m pip install fastapi uvicorn pyyaml numpy websockets --timeout 120 -i https://pypi.tuna.tsinghua.edu.cn/simple
)

python -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo       未安装 PyTorch — 使用 NumPy 引擎（无需下载，可正常运行）
    echo       若需 RSSM 神经网络版，请稍后运行「安装PyTorch-可选.bat」
) else (
    echo       PyTorch 已安装，config 中 backend 设为 auto 可启用 RSSM 引擎
)

echo [3/4] 等待端口释放...
timeout /t 2 /nobreak >nul

echo [4/4] 启动 Python 后端 (端口 %PORT%)...
echo.
echo  控制台地址: http://127.0.0.1:%PORT%/dashboard/
echo  接口文档:   http://127.0.0.1:%PORT%/docs
echo.
echo  请勿关闭本窗口；关闭即停止后端。
echo ========================================
echo.

python main.py
if errorlevel 1 (
    echo.
    echo [错误] 后端启动失败。请确认已安装依赖:
    echo        pip install -r requirements.txt
    pause
)
exit /b 0

:KillOld
echo [1/4] 关闭旧进程（端口 %PORT% + mqnn main.py）...
set "FOUND=0"
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":%PORT%" ^| findstr "LISTENING"') do (
    set "FOUND=1"
    echo       结束占用端口 PID %%p
    taskkill /F /PID %%p >nul 2>&1
)
for /f "tokens=2 delims=," %%p in ('wmic process where "CommandLine like '%%mqnn_v1\\main.py%%'" get ProcessId /format:csv 2^>nul ^| findstr /r "[0-9]"') do (
    set "FOUND=1"
    echo       结束 mqnn main.py PID %%p
    taskkill /F /PID %%p >nul 2>&1
)
for /f "tokens=2 delims=," %%p in ('wmic process where "CommandLine like '%%http.server %PORT%%%'" get ProcessId /format:csv 2^>nul ^| findstr /r "[0-9]"') do (
    set "FOUND=1"
    echo       结束 http.server %PORT% PID %%p
    taskkill /F /PID %%p >nul 2>&1
)
if "!FOUND!"=="0" echo       未发现需要关闭的旧进程
exit /b 0
