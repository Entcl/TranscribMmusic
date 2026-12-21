$ErrorActionPreference = "Stop"

Write-Host "== Music Transcriber v2.0-alpha setup ==" -ForegroundColor Cyan

# WinGet Links may not be present in the current shell immediately after installation.
$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
if (Test-Path $wingetLinks) {
    $env:PATH = "$wingetLinks;$env:PATH"
}

$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    throw "未找到 Python。请安装 Python 3.11/3.12，或使用你已验证可运行的 Python。"
}
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    $uvExe = Join-Path $wingetLinks "uv.exe"
    if (Test-Path $uvExe) { $uvCmd = Get-Item $uvExe }
}
if (-not $uvCmd) {
    throw "未找到 uv。请运行 winget install --id=astral-sh.uv -e，关闭并重新打开终端。"
}

Write-Host "Python:"; python --version
Write-Host "uv:"; uv --version

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}
$venvPython = Resolve-Path ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt
& $venvPython -m pip install -r requirements_transcription.txt

Write-Host "检查 MuScriptor CLI 依赖环境..." -ForegroundColor Yellow
uvx --torch-backend=cu128 muscriptor --help
if ($LASTEXITCODE -ne 0) {
    throw "MuScriptor CLI 环境检查失败。请查看上方错误；模型授权需在 Hugging Face 完成。"
}

Write-Host ""
Write-Host "安装完成。PyCharm 请将解释器指向 $venvPython" -ForegroundColor Green
Write-Host "启动命令：$venvPython -m streamlit run app.py" -ForegroundColor Green
