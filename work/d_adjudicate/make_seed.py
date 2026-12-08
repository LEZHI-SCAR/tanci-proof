# -*- coding: utf-8 -*-
"""D-⑨：把人工判断**预置**进工作台（断点不再依赖浏览器 localStorage）。

产出：work/d_adjudicate/judgment_seed.js
  window.SEED = { "<item_id>": {"v":"A","note":"…","ts":…}, ... }

同时把「机器初判」也一并打包（llm_full.js 已有），工作台启动时：
  · localStorage 有记录 ⇒ 用 localStorage（更新）
  · localStorage 为空 ⇒ 用 SEED 兜底
  · 两者都有 ⇒ 取 ts 较新者
"""
import os, csv, json, collections, argparse

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
JUDGED = os.path.join(BASE, "work", "d_pending_judged.tsv")
OUT = os.path.join(PACK, "judgment_seed.js")

ap = argparse.ArgumentParser()
ap.add_argument("--judged", default=JUDGED)
a = ap.parse_args()

rows = list(csv.DictReader(open(a.judged, encoding="utf-8"), delimiter="\t"))
seed = {}
for r in rows:
    if r.get("choice") not in ("A", "B", "U"):
        continue
    try:
        seed[str(int(r["item_id"]))] = {
            "v": r["choice"],
            "note": (r.get("note") or "").strip(),
            "ts": int(r.get("ts") or 0),
        }
    except (ValueError, TypeError):
        pass

with open(OUT, "w", encoding="utf-8") as f:
    f.write("window.SEED = " + json.dumps(seed, ensure_ascii=False) + ";\n")

d = collections.Counter(v["v"] for v in seed.values())
print("写出 %s：%d 条人工判断（A %d／B %d／U %d）"
      % (OUT, len(seed), d.get("A", 0), d.get("B", 0), d.get("U", 0)))
