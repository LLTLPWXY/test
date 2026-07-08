# 一键创建独立 conda 环境（无需 conda activate，绕过 PowerShell 脚本限制）
$ErrorActionPreference = "Stop"
$Conda = "D:\anaconda\Scripts\conda.exe"

if (-not (Test-Path $Conda)) {
    Write-Error "未找到 conda：$Conda，请修改脚本中的路径"
}

Set-Location $PSScriptRoot

Write-Host "Creating env bccl-csa (python 3.10)..."
& $Conda create -n bccl-csa python=3.10 -y

Write-Host "Installing dependencies..."
& $Conda run -n bccl-csa pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

Write-Host ""
Write-Host "Done. Run training with:"
Write-Host '  D:\anaconda\Scripts\conda.exe run -n bccl-csa python run_all.py'
Write-Host ""
Write-Host "Or set HF mirror first:"
Write-Host '  $env:HF_ENDPOINT = "https://hf-mirror.com"'
Write-Host '  D:\anaconda\Scripts\conda.exe run -n bccl-csa python run_all.py'
