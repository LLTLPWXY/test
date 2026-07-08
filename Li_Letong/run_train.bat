@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo venv not found
    exit /b 1
)

for /d /r %%i in (__pycache__) do @if exist "%%i" rd /s /q "%%i"

set HF_ENDPOINT=https://hf-mirror.com
echo full mode: 5 models, batch_size=4, max_length=384, 391 steps/epoch on task1_zh
echo.
".venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo.
".venv\Scripts\python.exe" run_all.py --team_name myteam --batch_size 4 --max_length 384 --num_epochs 6 %*
