@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Resume: skip completed tasks, train task2_en2zh + joint only
echo low_vram: batch_size=2 + gradient checkpointing
echo.
".venv\Scripts\python.exe" run_all.py --team_name myteam --skip_completed --only_tasks task2_en2zh,joint --low_vram --batch_size 2 --max_length 384 --num_epochs 6 %*
