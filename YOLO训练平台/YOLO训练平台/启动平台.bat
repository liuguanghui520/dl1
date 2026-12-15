@echo off
chcp 65001 >nul
setlocal
rem 使用启动文件所在目录，避免从快捷方式或其他工作目录启动时选错环境。
pushd "%~dp0" || exit /b 1
set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" -V >nul 2>&1
if errorlevel 1 (
    echo [错误] 当前项目的 .venv 无法启动，请在作业总目录运行 python setup_env.py 修复环境。
    popd
    pause
    exit /b 1
)
"%PYTHON%" run_gui.py
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
