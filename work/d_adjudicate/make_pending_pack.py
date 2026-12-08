# -*- coding: utf-8 -*-
"""D-③/D-④ 人工裁决包生成器（v3：修正格位 + 连续栏图证据）。

★ 证据设计（2026-11-23 修正）
  v1/v2 用「按格带裁的单字格」作证据。实测：
    · `_cells` 的格带与真实字形**错位约半格** ⇒ 裁出来是残字；
    · 通用 OCR 基线读这些单字的命中率：随机普通字 39.7%、異文候選 24.5%
      ⇒ **模型读不动清刻本单字**，裁图怎么改都救不回来。
  ⇒ 改为**以人为主裁决**，证据改为：
    ① `cell`  按格带裁的单字格（去白边）——目标字的近似字形；
    ② `strip` **连续**栏图（目标上下各 5.5 个格高），目标格**红框**标出
            —— 每个字都是**完整**的，人可直接读；
    ③ 刻本侧／整理本侧**文字上下文**（目标字高亮）——精确位置；
    ④ 整栏图（`col`）——疑难件回看用。

产出（落在 bshtmp/work/d_adjudicate/）：
  items.tsv / items.json / items.js   条目表
  crops/c_*.png  crops/s_*.png  crops/o_*.png
  pack_stat.json

层级（tier）＝**工作量排序**，不再是"可靠性"：
  C 校準批   200  从 P 抽，先做：测吞吐 + 校准口径
  P 待人工 21012  主力
  R 傾向參考 1000  抽樣：反证模型方向可信度

用法：python make_pending_pack.py [--limit N]
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, OrderedDict

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import ycrop  # noqa: E402

OUT = os.path.join(BASE, "work", "d_adjudicate")
CROP = os.path.join(OUT, "crops")
VERD = os.path.join(BASE, "work", "d_verdict_detail.tsv")
REFS = os.path.join(BASE, "work", "ycy_refs_fixed.npz")


def strat_sample(pool, n, rng):
    if n <= 0 or not pool:
        return []
    byj = OrderedDict()
    for r in pool:
        byj.setdefault(r["juan"], []).append(r)
    tot = len(pool)
    keys = list(byj)
    exact = {j: n * len(byj[j]) / tot for j in keys}
    base = {j: int(exact[j]) for j in keys}
    rest = n - sum(base.values())
    order = sorted(keys, key=lambda j: (-(exact[j] - base[j]), int(j)))
    for j in order[:max(0, rest)]:
        base[j] += 1
    out = []
    for j in keys:
        out += rng.sample(byj[j], min(base[j], len(byj[j])))
    rng.shuffle(out)
    return out[:n]


def select_items(rows, n_ref, n_cal, seed):
    rng = random.Random(seed)
    by_tier = {"裁决": [], "倾向参考": [], "待人工": []}
    for r in rows:
        by_tier[r["conf"]].append(r)
    p_pool = by_tier["待人工"]
    picks = [("P", r) for r in p_pool]
    picks += [("R", r) for r in strat_sample(by_tier["倾向参考"], n_ref, rng)]
    cal = strat_sample(p_pool, n_cal, rng)
    cal_ids = set(id(r) for r in cal)
    picks = [(("C" if id(r) in cal_ids else t), r) for t, r in picks]
    picks.sort(key=lambda x: (x[0] != "C", int(x[1]["rec_pos"])))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-ref", type=int, default=1000)
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--refs", default=REFS)
    ap.add_argument("--with-col", action="store_true",
                    help="同时导出整栏图（体积大，仅疑难件按需生成）")
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(CROP, exist_ok=True)

    print("[1/6] 读裁决明细 ...", flush=True)
    with open(VERD, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    picks = select_items(rows, a.n_ref, a.n_cal, a.seed)
    print("      P=%d R=%d C=%d" % (
        sum(1 for t, _ in picks if t == "P"),
        sum(1 for t, _ in picks if t == "R"),
        sum(1 for t, _ in picks if t == "C")), flush=True)

    print("[2/6] 载入修正格位映射 ...", flush=True)
    import build_ft_dataset as BFD
    rec, refs_old, _, npages = BFD.rebuild_stream_ft()
    if os.path.exists(a.refs):
        z = np.load(a.refs)
        fpage, fcol, fcell = z["page"], z["col"], z["cell"]
        print("      修正 refs %d 条（%s）" % (len(fpage), os.path.basename(a.refs)),
              flush=True)
    else:
        print("      ★ %s 不存在 → 退回旧口径（仅供自测）" % a.refs, flush=True)
        arr = np.array(refs_old, dtype=np.int32)
        fpage, fcol, fcell = arr[:, 0], arr[:, 1], arr[:, 2]

    if a.limit:
        picks = picks[:a.limit]

    src = ycrop.Source()
    items = []
    nf = Counter()
    for idx, (tier, r) in enumerate(picks):
        rp = int(r["rec_pos"])
        if rp >= len(fpage):
            continue
        page, col, cell = int(fpage[rp]), int(fcol[rp]), int(fcell[rp])

        cell_img = ycrop.char_crop(src, page, col, cell, want_run=False)
        if cell_img is not None:
            cell_img = Image.fromarray(cell_img)
        if cell_img is None:
            nf["cell"] += 1
        strip_img, tpos = ycrop.column_strip(src, page, col, cell)
        if strip_img is None:
            nf["strip"] += 1
        if a.with_col:
            col_img = ycrop.column_full(src, page, col, cell)
            if col_img is None:
                nf["col"] += 1
        else:
            col_img = None

        cn, sn, on = "c_%06d.png" % idx, "s_%06d.png" % idx, "o_%06d.png" % idx
        if cell_img is not None:
            cell_img.save(os.path.join(CROP, cn))
        if strip_img is not None:
            strip_img.save(os.path.join(CROP, sn))
        if col_img is not None:
            col_img.save(os.path.join(CROP, on))

        s, e = max(0, rp - 12), min(len(rec), rp + 13)
        items.append(dict(
            id=idx, tier=tier, juan=int(r["juan"]), rec_pos=rp,
            kb_pos=int(r["kb_pos"]) if r["kb_pos"].strip() else -1,
            dc=r["dc"], nc=r["np"], argmax=r["argmax"], margin=float(r["margin"]),
            model_verdict=r["verdict"], model_conf=r["conf"],
            truth="",
            ctx_k=rec[s:e], ctx_z=r["kb_ctx"],
            cell=("crops/" + cn) if cell_img is not None else "",
            strip=("crops/" + sn) if strip_img is not None else "",
            col=("crops/" + on) if col_img is not None else "",
        ))
        if (idx + 1) % 2000 == 0:
            print("      已处理 %d/%d（%.0fs）" % (idx + 1, len(picks), time.time() - t0),
                  flush=True)

    print("[3/6] 裁图完成：缺 cell %d｜缺 strip %d｜缺 col %d"
          % (nf["cell"], nf["strip"], nf["col"]), flush=True)

    cols = ["id", "tier", "juan", "rec_pos", "kb_pos", "dc", "nc", "argmax",
            "margin", "model_verdict", "model_conf", "truth", "ctx_k", "ctx_z",
            "cell", "strip", "col"]
    with open(os.path.join(OUT, "items.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for it in items:
            w.writerow(it)
    json.dump(items, open(os.path.join(OUT, "items.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    with open(os.path.join(OUT, "items.js"), "w", encoding="utf-8", newline="\n") as f:
        f.write("window.ITEMS = ")
        json.dump(items, f, ensure_ascii=False)
        f.write(";\n")
    print("[4/6] 条目表已写", flush=True)

    stat = {}
    for it in items:
        s2 = stat.setdefault(it["tier"], {"n": 0, "juan": Counter()})
        s2["n"] += 1
        s2["juan"][it["juan"]] += 1
    json.dump({k: {"n": v["n"], "juan": dict(sorted(v["juan"].items()))}
               for k, v in stat.items()},
              open(os.path.join(OUT, "pack_stat.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[5/6] 分卷统计已写", flush=True)
    print("[6/6] 完成（%.0fs）" % (time.time() - t0), flush=True)
    for k in ("C", "P", "R"):
        if k in stat:
            print("  %s: %d 条" % (k, stat[k]["n"]))
    print("-> %s" % OUT)


if __name__ == "__main__":
    main()
