@echo off
cd /d "D:\Program Files\WorkBuddy\bshtmp"
"C:\Users\27968\.workbuddy\binaries\python\envs\default\Scripts\python.exe" paddleocr_repo\tools\train.py -c configs_ft_cpu.yml >> logs\train_ft_full_20261112.log 2>&1
