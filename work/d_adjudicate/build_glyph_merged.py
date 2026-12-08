# -*- coding: utf-8 -*-
"""
D-⑰ 统一字形批次（跨书）—— 玉釧緣 + 金魚緣 合并

═══ 判定问题（两书完全相同）═══
    「刻本此处刻的是俗体/简体形（如『云』），还是繁体规范形（如『雲』）？」
      A = 刻本真形，保留     B = OCR 误识，应还原     U = 看不清
⇒ 同一字形合并成一批 ⇒ 一批一个口径 ⇒ 可分派、可并行。

═══ 数据来源 ═══
玉釧緣：裁决包 items.tsv 里 dc ∈ 歧义字 且有已目视验证证据图（zoom_all）⇒ 780 条
金魚緣：单源（无整理本），由 build_jinyuan_pack.py 现裁证据图 ⇒ 2663 条

═══ 产出 ═══
  work/d_adjudicate/glyph_batches2/hNN_<字形>.tsv
  work/d_adjudicate/glyph_batches2.js
"""
import os
import csv
import json
import glob
import sys
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
sys.path.insert(0, PACK)
import ambig_rule
import opencc

AMBIG, _ = ambig_rule.build_ambig()
cc = opencc.OpenCC("s2t")

ZOOM_ALL = os.path.join(PACK, "zoom_all")
JY_TSV = os.path.join(PACK, "packs", "jinyuan", "items.tsv")
OUTDIR = os.path.join(PACK, "glyph_batches2")

COLS = ["batch", "book", "book_cn", "item_id", "rec_pos", "page", "col", "cell",
        "glyph", "s2t", "kb", "ctx", "ci", "zoom"]


def _ctx_index(ctx, glyph, expect):
    """目標字在 ctx 中的下標。prefer=expect 命中即用；否則退回首次出現位置。"""
    if not ctx or not glyph:
        return 0
    if 0 <= expect < len(ctx) and ctx[expect] == glyph:
        return expect
    k = ctx.find(glyph)
    return k if k >= 0 else 0


def _ctx_index(ctx, glyph, expect):
    """目標字在 ctx 中的下標。prefer=expect 命中即用；否則退回首次出現位置。"""
    if not ctx or not glyph:
        return 0
    if 0 <= expect < len(ctx) and ctx[expect] == glyph:
        return expect
    k = ctx.find(glyph)
    return k if k >= 0 else 0


def load_ycy():
    """玉釧緣：新裁的证据图（packs/yuchuanyuan）＋ 裁决包元信息"""
    src = os.path.join(PACK, "packs", "yuchuanyuan", "items.tsv")
    if not os.path.exists(src):
        return []
    items = {int(r["id"]): r for r in csv.DictReader(
        open(os.path.join(PACK, "items.tsv"), encoding="utf-8"), delimiter="\t")}
    out = []
    with open(src, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            it = items.get(int(r["item_id"]), {})
            out.append(dict(
                book="ycy", book_cn="玉釧緣", item_id=int(r["item_id"]),
                rec_pos=int(r["rec_pos"]), page=r.get("page", ""),
                col=r.get("col", ""), cell=r.get("cell", ""),
                glyph=r["glyph"], s2t=r["s2t"],
                kb=it.get("nc", ""), ctx=it.get("ctx_k", "") or r.get("ctx", ""),
                ci=_ctx_index(it.get("ctx_k", "") or r.get("ctx", ""), r["glyph"], 12),
                zoom=r["zoom"],
            ))
    return out


def load_jy():
    """金魚緣：单源裁决包"""
    if not os.path.exists(JY_TSV):
        return []
    out = []
    with open(JY_TSV, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.append(dict(
                book="jy", book_cn="金魚緣", item_id=int(r["id"]),
                rec_pos=int(r["gpos"]), page=r["page"], col=r["item"],
                cell=r["item_pos"], glyph=r["glyph"], s2t=r["s2t"],
                kb="", ctx=r["ctx"],
                ci=_ctx_index(r["ctx"], r["glyph"], min(int(r["body_pos"]), 10)),
                zoom=r["zoom"],
            ))
    return out


def main():
    rows = load_ycy() + load_jy()
    ny = len([r for r in rows if r["book"] == "jy"])
    print("  载入：玉釧緣 %d 条 ＋ 金魚緣 %d 条 ＝ %d"
          % (len(rows) - ny, ny, len(rows)))

    by = collections.defaultdict(list)
    for r in rows:
        by[r["glyph"]].append(r)

    os.makedirs(OUTDIR, exist_ok=True)
    for f in glob.glob(os.path.join(OUTDIR, "*.tsv")):
        os.remove(f)

    data = {}
    idx = []
    for gi, (glyph, rs) in enumerate(sorted(by.items(), key=lambda kv: -len(kv[1]))):
        rs.sort(key=lambda r: (r["book"], r["rec_pos"]))
        fn = "h%03d_%s.tsv" % (gi, glyph)
        with open(os.path.join(OUTDIR, fn), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            for r in rs:
                w.writerow(r)
        data[str(gi)] = [{
            "i": r["item_id"], "r": r["rec_pos"], "b": r["book"],
            "g": r["glyph"], "s": r["s2t"], "n": r["kb"], "c": r["ctx"],
            "x": r["ci"],
            "z": r["zoom"], "k": r["book_cn"],
        } for r in rs]
        books = sorted(set(r["book"] for r in rs))
        idx.append([gi, glyph, len(rs), fn, ",".join(books),
                    sum(1 for r in rs if r["book"] == "ycy"),
                    sum(1 for r in rs if r["book"] == "jy")])

    with open(os.path.join(PACK, "glyph_batch_index2.tsv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["batch", "glyph", "n", "file", "books", "n_ycy", "n_jy"])
        w.writerows(idx)

    payload = {
        "GBATCH2": {k: {"g": v[0]["g"], "n": len(v), "s2t": v[0]["s"],
                        "b": sorted(set(x["b"] for x in v))}
                    for k, v in data.items()},
        "GDATA2": data,
    }
    with open(os.path.join(PACK, "glyph_batches2.js"), "w", encoding="utf-8") as f:
        f.write("window.GBATCH2=" + json.dumps(payload["GBATCH2"], ensure_ascii=False) + ";\n")
        f.write("window.GDATA2=" + json.dumps(payload["GDATA2"], ensure_ascii=False) + ";\n")

    print("\n  ★ %d 批 / %d 条（玉釧緣 %d｜金魚緣 %d）"
          % (len(data), sum(len(v) for v in data.values()), len(rows) - ny, ny))
    print("  top 12：")
    for gi, glyph, n, fn, books, a, b in idx[:12]:
        print("     批#%-3d %-4s %4d 条  (釧%4d／魚%4d)" % (gi, glyph, n, a, b))
    print("  → %s" % OUTDIR)


if __name__ == "__main__":
    main()
