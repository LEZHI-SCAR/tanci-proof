"""
D-⑮：把 130 个字形批次内嵌成工作台用的 glyph_batches.js

结构：
  window.GBATCH   = {batchIdx: {g:字形, n:条数, f:文件名}}
  window.GBDATA   = {batchIdx: [{rec_pos,page,col,cell,glyph,s2t,kb,ctx,zoom}]}
"""
import os, csv, json, glob

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
BDIR = os.path.join(PACK, "glyph_batches")

idx = {}
for r in csv.DictReader(open(os.path.join(PACK, "glyph_batch_index.tsv"), encoding="utf-8"),
                        delimiter="\t"):
    idx[r["batch"]] = r

data = {}
for f in sorted(glob.glob(os.path.join(BDIR, "g*.tsv"))):
    rows = list(csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"))
    if not rows:
        continue
    b = rows[0].get("batch") or os.path.basename(f).split("_")[0][1:]
    data[b] = [{
        "r": int(x["rec_pos"]), "p": int(x["page"]), "c": int(x["col"]),
        "k": int(x["cell"]), "g": x["glyph"], "s": x.get("s2t", ""),
        "kb": x.get("kb", ""), "ctx": x.get("ctx", ""), "z": x.get("zoom", ""),
    } for x in rows]

payload = {
    "GBATCH": {k: {"g": (v[0]["g"] if v else ""), "n": len(v),
                    "s2t": (v[0]["s"] if v else "")}
               for k, v in data.items()},
    "GBDATA": data,
}
out = os.path.join(PACK, "glyph_batches.js")
with open(out, "w", encoding="utf-8") as f:
    f.write("window.GBATCH=" + json.dumps(payload["GBATCH"], ensure_ascii=False) + ";\n")
    f.write("window.GBDATA=" + json.dumps(payload["GBDATA"], ensure_ascii=False) + ";\n")
print("写出 %s（%.1f KB，%d 批，%d 条）"
      % (out, os.path.getsize(out) / 1024, len(data), sum(len(v) for v in data.values())))
