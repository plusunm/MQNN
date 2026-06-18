@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo   MQNN — PyTorch 可选安装（非必须）
echo ========================================
echo.
echo 说明：MQNN 默认使用 NumPy 引擎，无需 PyTorch 即可运行。
echo       仅当您需要完整 RSSM 神经网络训练时才需安装。
echo.

python -c "import torch; print('PyTorch 已安装:', torch.__version__)" 2>nul
if not errorlevel 1 (
    echo 无需重复安装。
    pause
    exit /b 0
)

set "WHEEL_DIR=%~dp0vendor\wheels"
if exist "%WHEEL_DIR%\torch*.whl" (
    echo [方式1] 发现本地 wheel，离线安装...
    for %%f in ("%WHEEL_DIR%\torch*.whl") do (
        python -m pip install "%%f"
        goto :Verify
    )
)

echo [方式2] 尝试 PyTorch 官方 CPU 源（可能较慢）...
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu --timeout 600 --retries 5 --no-cache-dir
if not errorlevel 1 goto :Verify

echo [方式3] 尝试上海交大镜像...
python -m pip install torch==2.5.1+cpu -f https://mirror.sjtu.edu.cn/pytorch-wheels/torch_stable.html --timeout 300
if not errorlevel 1 goto :Verify

echo.
echo ========================================
echo   全部在线安装失败（国内网络常见）
echo ========================================
echo.
echo 请用手动离线方式（推荐）：
echo.
echo 1. 用浏览器或迅雷下载以下文件（约 123MB）：
echo    https://download.pytorch.org/whl/cpu/torch-2.5.1%%2Bcpu-cp311-cp311-win_amd64.whl
echo    （Python 3.11 + Windows 64位）
echo.
echo 2. 将下载的 .whl 文件放到：
echo    %WHEEL_DIR%
echo.
echo 3. 再次运行本脚本，或执行：
echo    pip install vendor\wheels\torch-*.whl
echo.
echo 4. 安装成功后，编辑 config\default.yaml：
echo    backend: auto
echo    然后重启后端。
echo.
pause
exit /b 1

:Verify
python -c "import torch; print('安装成功! PyTorch', torch.__version__)"
if errorlevel 1 (
    echo 验证失败
    pause
    exit /b 1
)
echo.
echo 请将 config\default.yaml 中 backend 改为 auto 或 torch，然后重启后端。
pause
exit /b 0
