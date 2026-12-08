@echo off
cd /d "D:\Program Files\WorkBuddy\bshtmp"
"C:\Users\27968\.workbuddy\binaries\python\envs\default\Scripts\python.exe" train_punct_bert.py --data pdata2 --epochs 2 --threads 12 --out models/punct_bert_p4.pt > logs\bert_train_p4.log 2>&1
echo DONE > logs\bert_train_p4.done
