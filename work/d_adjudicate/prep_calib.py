# -*- coding: utf-8 -*-
"""D-⑥：为 LLM 标定集准备证据图。

用我已判定的 138 条（judgment_D4_C_113 / judgment_D4_R_24）作参考真值，
为每条生成两种证据图：
  strip —— 同栏连续图，目标格红框（上下各 5.5 格）
  zoom  —— 同栏连续图，目标格红框（上下各 2 格），字更大、更省 token

输出：work/d_adjudicate/calib_items.json
"""
import os, sys, json, csv, base64, argparse

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import ycrop
import numpy as np
from PIL import Image

PACK = os.path.join(BASE, "work", "d_adjudicate")
JUD = os.path.join(PACK, "judgment")
OUT = os.path.join(PACK, "calib_items.json")
ZOOM = os.path.join(PACK, "zoom")
REFS = os.path.join(BASE, "work", "ycy_refs_fixed.npz")


def load_judged():
    J = {}
    for fn in ("judgment_D4_C_113.tsv", "judgment_D4_R_24.tsv"):
        p = os.path.join(JUD, fn)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"):
            J[int(r["item_id"])] = r
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    items = {int(r["id"]): r for r in
             csv.DictReader(open(os.path.join(PACK, "items.tsv"), encoding="utf-8"),
                            delimiter="\t")}
    J = load_judged()
    print("已判定条目 %d 条" % len(J))

    z = np.load(REFS)
    fpage, fcol, fcell = z["page"], z["col"], z["cell"]
    src = ycrop.Source()
    os.makedirs(ZOOM, exist_ok=True)

    out = []
    n_ok = 0
    for iid in sorted(J):
        it = items.get(iid)
        if it is None:
            continue
        rp = int(it["rec_pos"])
        page, col, cell = int(fpage[rp]), int(fcol[rp]), int(fcell[rp])
        rec = {"id": iid, "tier": it["tier"], "juan": int(it["juan"]),
               "rec_pos": rp, "kb_pos": it.get("kb_pos", ""),
               "dc": it["dc"], "nc": it["nc"],
               "ctx_k": it.get("ctx_k", ""), "ctx_z": it.get("ctx_z", ""),
               "strip": it.get("strip", ""), "cell": it.get("cell", ""),
               "truth": J[iid]["choice"], "note": J[iid].get("note", "")}
        # zoom 图
        try:
            img, box = ycrop.column_strip(src, page, col, cell, span=2.0)
            if img is not None:
                p = os.path.join(ZOOM, "z_%05d.png" % iid)
                img.save(p)
                rec["zoom"] = p
                rec["zoom_box"] = list(box) if box else None
        except Exception as e:
            rec["zoom"] = None
        # 相对路径（Node 侧用 BASE 拼）；items.tsv 里存的是相对 PACK 的路径
        for k in ("strip", "cell", "zoom"):
            v = rec.get(k)
            if not v:
                rec[k] = None
                continue
            cands = [v] if os.path.isabs(v) else [
                os.path.join(PACK, v), os.path.join(BASE, v)]
            hit = next((c for c in cands if os.path.exists(c)), None)
            rec[k] = (os.path.relpath(hit, BASE).replace("\\", "/")
                      if hit else None)
        out.append(rec)
        n_ok += 1

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出 %s：%d 条（含 zoom 图 %d 条）"
          % (a.out, len(out), sum(1 for r in out if r.get("zoom"))))


if __name__ == "__main__":
    main()
