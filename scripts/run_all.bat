@echo off
REM Full experiment on a Windows laptop. Run from the repo root with the venv active.
REM Caching steps are resumable: if the laptop sleeps or you stop it, just run again.
python run.py check || exit /b 1
python run.py estimate
python run.py cache-det || exit /b 1
python run.py cache-depth || exit /b 1
python run.py sweep --split train_half || exit /b 1
python run.py sweep --split val_half || exit /b 1
python run.py analyze --split val_half || exit /b 1
python run.py demo --seq MOT17-09 --frames 150 --policy od_margin_thr0.7 --video data\results\demo_MOT17-09.mp4
