# 使用镜像下载模型到项目 models/ 目录
$env:HF_ENDPOINT = "https://hf-mirror.com"

Set-Location $PSScriptRoot

Write-Host "HF_ENDPOINT = $env:HF_ENDPOINT"
Write-Host "Downloading model to ..\models\"
Write-Host ""

python download_model.py @args

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Download complete. Start training with:"
    Write-Host "  python run_all.py"
}
