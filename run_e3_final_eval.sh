#!/usr/bin/env bash
# 等 E-3 两个训练进程退出 → 自动跑最终 A/B 评测（含阈值扫描）
set -u
BASE="D:/Program Files/WorkBuddy/bshtmp"
PY="C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe"

cd "$BASE"

# --- 等待训练进程结束 ---
while true; do
  n=$(tasklist 2>/dev/null | grep -ci "python.exe" || true)
  # 训练进程的特征：内存 > 1GB
  big=$(tasklist 2>/dev/null | grep -i "python.exe" | awk '{gsub(/,/,"",$5); if ($5+0 > 900000) c++} END{print c+0}')
  if [ "${big:-0}" -lt 2 ]; then
    break
  fi
  sleep 30
done

echo "=== 训练进程已结束，开始最终 A/B 评测 ==="
date

for pair in "models/punct_cand_p1.pt cand cand" "models/punct_free_lhm.pt free free" "models/punct_bert_p10.pt p10 free"; do
  set -- $pair
  ck=$1; tag=$2
  # ⚠️ --mode 只接受 cand|free；p10 检查点本身就是 free 通道。
  #    ⚠️ tag 决定日志文件名、mode 决定模型结构，两者必须分开写，
  #    否则第三个 pair 会把 p10 的结果写进 free 的日志（覆盖）。
  mode=${3:-$tag}
  echo ""
  echo "##################### 评测 $tag ($ck) mode=$mode #####################"
  "$PY" eval_cand_punct.py --ckpt "$ck" --mode "$mode" --scan 8 --threads 6 \
      --out "logs/e3_final_${tag}.json" 2>&1 | tee "logs/e3_final_${tag}.log" \
      | grep -vE "Loading weights|UNEXPECTED|^Key|^---|^$|Notes:|^-|^cls\.|LOAD REPORT"
done

echo ""
echo "=== 全部评测完成 ==="
date
