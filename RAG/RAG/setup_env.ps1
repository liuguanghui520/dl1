# 单独部署 RAG 时运行 .\setup_env.ps1，也可用 -BasePython 指定解释器。
param(
    [string]$BasePython,
    [string]$PipIndex = "https://mirrors.aliyun.com/pypi/simple/"
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = Join-Path $root ".venv"
$py = Join-Path $venv "Scripts\python.exe"

# 解压过来的 python.exe 可能仍引用旧电脑的安装目录，须实际启动检查。
$ready = Test-Path -LiteralPath $py -PathType Leaf
if ($ready) {
    & $py -I -c "import pip, sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))"
    $ready = $LASTEXITCODE -eq 0
}
if (-not $ready) {
    if ($BasePython) {
        & $BasePython -m venv $venv
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        uv run --no-project --offline --python 3.11 python -m venv $venv
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv $venv
    } else {
        python -m venv $venv
    }
    if ($LASTEXITCODE -ne 0) { throw "创建 .venv 失败，请用 -BasePython 指定本机 Python 3.11。" }
}

function Invoke-RagPython {
    & $py -X utf8 @args
    if ($LASTEXITCODE -ne 0) { throw "RAG 环境准备失败，退出码 $LASTEXITCODE。" }
}

Write-Host "`n[1/5] 升级 pip ..."
Invoke-RagPython -m pip install --quiet --upgrade pip -i $PipIndex

Write-Host "[2/5] 安装依赖（chromadb / sentence-transformers / 文档解析，首次约 1.5 GB）..."
Invoke-RagPython -m pip install -r (Join-Path $root "requirements.txt") -i $PipIndex

Write-Host "`n[3/5] 准备本地嵌入模型 bge-small-zh-v1.5 ..."
Invoke-RagPython (Join-Path $root "tools\download_model.py")

Write-Host "`n[4/5] 环境自检 ..."
Invoke-RagPython (Join-Path $root "steps\step0_env.py")

# ---------------------------------------------------------------- 图形界面依赖
# PyQt5 不装进项目 .venv：工程路径含中文，Qt5 在非 ASCII 目录下加载不到平台插件。
$qtLibs = if ($env:RAG_QT_LIBS) { $env:RAG_QT_LIBS } else { Join-Path $env:LOCALAPPDATA "YOLOPlatform\pylibs" }
Write-Host "`n[5/5] 图形界面依赖：$qtLibs"
if (Test-Path -LiteralPath (Join-Path $qtLibs "PyQt5\Qt5\plugins\platforms\qwindows.dll")) {
    Write-Host "已存在，跳过安装。"
} else {
    New-Item -ItemType Directory -Force -Path $qtLibs | Out-Null
    Invoke-RagPython -m pip install --target $qtLibs "PyQt5==5.15.11" -i $PipIndex
}
Write-Host "`n图形界面离屏自检 ..."
Invoke-RagPython (Join-Path $root "steps\step9_gui_check.py")

Write-Host ""
Write-Host "完成。以后统一使用这个解释器："
Write-Host "    $py"
Write-Host "打开图形界面： $py run_gui.py    （或双击 启动界面.bat）"
Write-Host "命令行示例：   $py run.py build; $py run.py ask `"RAG 上线前要检查哪些工程项`""
