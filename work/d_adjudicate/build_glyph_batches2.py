"""
D-⑮（修正版）：歧义字批次 —— **只收录有已验证证据图的条目**

★ 教训（勿重踩）：为「不在裁决包内」的歧义字位置重建证据图时，
  栏定位（4-gram 倒排）与栏内位定位（格带中心→墨迹段）**都还有误差**，
  实测裁出的字与目标字不符（如目标「萬」却裁出「花」）⇒
  **宁可交付「证据待补」标记，也不交付可能指错字的图**。

⇒ 本脚本只用**已目视验证可靠**的 zoom_all 图（D-⑪：#1「驗」、#6「粗」、#9「問」红框均准）
  ——它们覆盖裁决包里全部 780 条歧义字条目，按字形分批。

产出：
  work/d_adjudicate/glyph_batches/gNN_<字形>.tsv   （含 zoom 路径 + 可靠标记）
  work/d_adjudicate/glyph_batches.js                （工作台用）
  work/d_adjudicate/glyph_batch_index.tsv
"""
import csv, json, os, collections, sys
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
sys.path.insert(0, os.path.join(PACK))
import ambig_rule
AMBIG, _ = ambig_rule.build_ambig()
cc = opencc.OpenCC("s2t")

ZOOM_ALL = os.path.join(PACK, "zoom_all")
OUTDIR = os.path.join(PACK, "glyph_batches")
os.makedirs(OUTDIR, exist_ok=True)

items = list(csv.DictReader(open(os.path.join(PACK, "items.tsv"), encoding="utf-8"), delimiter="\t"))
za = set(os.path.splitext(f)[0] for f in os.listdir(ZOOM_ALL))

# 裁决包里的歧义字条目（有可靠证据图）
amb = [it for it in items if it["dc"] in AMBIG and ("z_%05d" % int(it["id"])) in za]
print("裁决包歧义字条目（有已验证证据图）：%d 条" % len(amb))

by_glyph = collections.defaultdict(list)
for it in amb:
    by_glyph[it["dc"]].append(it)
print("涉及 %d 种字形" % len(by_glyph))

# 参考：校记里「刻第N字 ↔ 整理本字」的对应（用于批次表附参考）
kj = {}
for ln in open(r"D:\文稿夹\新书\玉钏缘-校記（雙源對校）.txt", encoding="utf-8"):
    import re
    m = re.match(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」", ln.strip())
    if m:
        kj[int(m.group(1))] = m.group(3)

idx_rows = []
data = {}
for gi, (glyph, rows) in enumerate(sorted(by_glyph.items(), key=lambda kv: -len(kv[1]))):
    rows.sort(key=lambda r: int(r["rec_pos"]))
    fn = "g%02d_%s.tsv" % (gi, glyph)
    p = os.path.join(OUTDIR, fn)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["batch", "item_id", "rec_pos", "juan", "tier", "dc", "nc", "ctx_k", "kb", "zoom"])
        for r in rows:
            rp = int(r["rec_pos"])
            w.writerow([gi, r["id"], rp, r["juan"], r["tier"], r["dc"], r["nc"],
                        r["ctx_k"], r["nc"],
                        "zoom_all/z_%05d.png" % int(r["id"])])
    data[str(gi)] = [{
        "i": int(r["id"]), "r": int(r["rec_pos"]), "g": r["dc"], "n": r["nc"],
        "c": r["ctx_k"], "k": r["nc"],
        "z": "zoom_all/z_%05d.png" % int(r["id"]),
    } for r in rows]
    idx_rows.append([gi, glyph, len(rows), fn, len(set(r["nc"] for r in rows))])
    print("   批#%-3d %-3s %4d 条" % (gi, glyph, len(rows)))

with open(os.path.join(PACK, "glyph_batch_index.tsv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["batch", "glyph", "n", "file", "n_kb"])
    w.writerows(idx_rows)

payload = {
    # s2t = 该字形的常见对应繁体（判定参照；一对多字形只取 opencc 默认，仅作参照）
    "GBATCH": {k: {"g": v[0]["g"], "n": len(v), "s2t": cc.convert(v[0]["g"])}
               for k, v in data.items()},
    "GBDATA": data,
}
with open(os.path.join(PACK, "glyph_batches.js"), "w", encoding="utf-8") as f:
    f.write("window.GBATCH=" + json.dumps(payload["GBATCH"], ensure_ascii=False) + ";\n")
    f.write("window.GBDATA=" + json.dumps(payload["GBDATA"], ensure_ascii=False) + ";\n")
print("\n写出 glyph_batches.js（%d 批 / %d 条）" % (len(data), sum(len(v) for v in data.values())))
