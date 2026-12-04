#!/usr/bin/env bash
# Full experiment (Linux / macOS / Git-Bash). Run from the repo root with the venv active.
# Caching steps are resumable: if interrupted, just run again.
set -e
python run.py check
python run.py estimate
python run.py cache-det
python run.py cache-depth
python run.py sweep --split train_half
python run.py sweep --split val_half
python run.py analyze --split val_half
python run.py demo --seq MOT17-09 --frames 150 --policy od_margin_thr0.7 --video data/results/demo_MOT17-09.mp4
