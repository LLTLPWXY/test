# 使用 HuggingFace 镜像训练 Task1 主模型（国内网络推荐）
$env:HF_ENDPOINT = "https://hf-mirror.com"

Set-Location $PSScriptRoot

Write-Host "HF_ENDPOINT = $env:HF_ENDPOINT"
Write-Host "Training ZH + EN models..."

python run_all.py @args
