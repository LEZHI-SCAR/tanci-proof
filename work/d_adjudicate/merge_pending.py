# -*- coding: utf-8 -*-
"""D-③/D-④ 人工裁决结果合并器。

输入：若干份人工导出的 `judgment_*.tsv`（列：item_id, tier, juan, rec_pos,
      dc, nc, choice, note, ts）
输出：
  work/d_pending_judged.tsv    逐条人工结论（与 items.tsv 同序）
  work/d_pending_summary.json  汇总（分层、分卷、校准批准确率）

用法：
  python merge_pending.py work/d_adjudicate/judgment/*.tsv
  python merge_pending.py --dir work/d_adjudicate/judgment
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUT_DIR = os.path.join(BASE, "work")
PACK = os.path.join(OUT_DIR, "d_adjudicate")
OUT_TSV = os.path.join(OUT_DIR, "d_pending_judged.tsv")
OUT_JSON = os.path.join(OUT_DIR, "d_pending_summary.json")

VERDICT = {"A": "整讹刻正", "B": "刻讹整正", "U": "待人工"}
TRUTH = {"整讹刻正": "A", "刻讹整正": "B", "待人工": "U"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--dir", default="")
    a = ap.parse_args()

    files = list(a.files)
    if a.dir:
        files += sorted(glob.glob(os.path.join(a.dir, "*.tsv")))
    if not files:
        print("★ 沒有輸入檔")
        return 2
    print("讀入 %d 份表" % len(files))

    items = {}
    with open(os.path.join(PACK, "items.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            items[int(r["id"])] = r

    judged = {}
    dup = 0
    for fp in files:
        with open(fp, encoding="utf-8-sig") as f:
            rd = csv.DictReader(f, delimiter="\t")
            for r in rd:
                if "item_id" not in r:
                    continue
                try:
                    iid = int(r["item_id"])
                except (TypeError, ValueError):
                    continue
                ch = (r.get("choice") or "").strip().upper()
                if ch not in ("A", "B", "U"):
                    continue
                if iid in judged:
                    dup += 1
                judged[iid] = dict(choice=ch, note=(r.get("note") or "").strip(),
                                   src=os.path.basename(fp),
                                   ts=int(r.get("ts") or 0))
    print("  有效判讀 %d 條（重複覆蓋 %d 條）" % (len(judged), dup))

    rows = []
    for iid in sorted(items):
        it = items[iid]
        j = judged.get(iid)
        rows.append(dict(
            item_id=iid, tier=it["tier"], juan=it["juan"], rec_pos=it["rec_pos"],
            kb_pos=it["kb_pos"], dc=it["dc"], nc=it["nc"],
            choice=(j["choice"] if j else ""),
            verdict=(VERDICT[j["choice"]] if j else ""),
            note=(j["note"] if j else ""),
            truth=it.get("truth", ""),
            src=(j["src"] if j else ""),
        ))
    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # ---- 汇总 ----
    by_tier = defaultdict(Counter)
    by_juan = defaultdict(Counter)
    n_j = 0
    calib_tot = calib_ok = 0
    for r in rows:
        if not r["choice"]:
            continue
        n_j += 1
        by_tier[r["tier"]][r["choice"]] += 1
        by_juan[r["juan"]][r["choice"]] += 1
        if r["tier"] == "C" and r["truth"]:
            calib_tot += 1
            if TRUTH.get(r["truth"]) == r["choice"]:
                calib_ok += 1
    summary = dict(
        n_items=len(items), n_judged=n_j,
        coverage=round(n_j / max(1, len(items)), 4),
        by_tier={k: dict(v) for k, v in by_tier.items()},
        by_juan={str(k): dict(v) for k, v in sorted(by_juan.items())},
        calib=dict(n=calib_tot, correct=calib_ok,
                   acc=round(calib_ok / calib_tot, 4) if calib_tot else None),
    )
    json.dump(summary, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== 人工裁決匯總 ===")
    print("總條目 %d｜已判 %d（%.1f%%）" % (len(items), n_j, 100.0 * n_j / max(1, len(items))))
    for t in ("P", "R", "C"):
        if t in by_tier:
            c = by_tier[t]
            tot = sum(c.values())
            print("  %s：%d ｜刻本為正 %d｜整理本為正 %d｜存疑 %d"
                  % (t, tot, c["A"], c["B"], c["U"]))
    if calib_tot:
        print("  校準批準確率：%d/%d = %.1f%%" % (calib_ok, calib_tot, 100.0 * calib_ok / calib_tot))
    print("-> %s" % OUT_TSV)
    print("-> %s" % OUT_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
