@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "PORT=8765"
set "URL=http://127.0.0.1:%PORT%/dashboard/"

echo ========================================
echo   MQNN Agent OS v1 — 打开控制台
echo ========================================
echo.

call :KillOld

echo [2/4] 后台启动后端（新窗口）...
start "MQNN-Backend" /D "%~dp0" cmd /k ""%~dp0启动后端.bat""

echo [3/4] 等待后端就绪（最多 30 秒）...
set "READY=0"
for /L %%i in (1,1,30) do (
    python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:%PORT%/health', timeout=2)" >nul 2>&1
    if not errorlevel 1 (
        set "READY=1"
        goto :OpenBrowser
    )
    timeout /t 1 /nobreak >nul
)

echo [警告] 暂未检测到后端响应，仍将打开浏览器。
echo        请查看标题为 MQNN-Backend 的窗口是否有报错。

:OpenBrowser
echo [4/4] 打开浏览器...
start "" "%URL%"
echo.
echo 控制台: %URL%
echo 健康检查: http://127.0.0.1:%PORT%/health
echo.
pause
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
timeout /t 2 /nobreak >nul
exit /b 0
