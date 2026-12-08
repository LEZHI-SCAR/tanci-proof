# -*- coding: utf-8 -*-
"""路线 C 评估：从已存 c_probe 产物对比行级 v0（无需重跑 OCR）。

产物：books/jinyuan_ms/c_probe/pNNNN.json（v2 layout 探针，含 C1/C2）
      books/jinyuan_ms/ocr_row/pNNNN.json（v0 行级基线）
输出：work/c_eval_summary.json + work/c_eval_samples/pNNNN.cmp.txt（人工判读）
"""
import json
import os
import re

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(BASE, "books", "jinyuan_ms", "c_probe")
ROW = os.path.join(BASE, "books", "jinyuan_ms", "ocr_row")
OUT = os.path.join(BASE, "work")
SMP = os.path.join(OUT, "c_eval_samples")
HAN = re.compile(r"[\u3400-\u9fff]")
PAGES = [100, 150, 200, 300, 400]


def stats(texts, scores):
    hz = sum(len(HAN.findall(t)) for t in texts)
    return dict(hanzi=hz, items=len(texts),
                mean_score=round(float(np.mean(scores)), 4) if scores else 0.0,
                seven=sum(1 for t in texts if len(HAN.findall(t)) == 7))


def main():
    os.makedirs(SMP, exist_ok=True)
    rows = []
    for g1 in PAGES:
        pf = os.path.join(PROBE, "p%04d.json" % g1)
        rf = os.path.join(ROW, "p%04d.json" % g1)
        if not os.path.exists(pf):
            print("skip p%d (no probe)" % g1)
            continue
        pr = json.load(open(pf, encoding="utf-8"))
        rr = json.load(open(rf, encoding="utf-8"))
        v0 = stats([i["text"] for i in rr["items"]],
                   [i["score"] for i in rr["items"]])
        c1 = stats([c["text"] for c in pr["c1"]["columns"]] +
                   [h["text"] for h in pr["c1"]["horiz"]],
                   [c["score"] for c in pr["c1"]["columns"]] +
                   [h["score"] for h in pr["c1"]["horiz"]])
        c2 = stats([c["text"] for c in pr["c2"]["columns"]] +
                   [h["text"] for h in pr["c2"]["horiz"]],
                   [c["score"] for c in pr["c2"]["columns"]] +
                   [h["score"] for h in pr["c2"]["horiz"]])
        rows.append(dict(page=g1, v0=v0, c1=c1, c2=c2,
                         n_cols=pr["n_cols"],
                         n_straight=pr["c2"]["n_straight"]))
        # 人工判读并排文件
        out = ["# p%04d  v0(行级) vs C1(定栏排序) vs C2(定栏+拉直重识别)", "",
               "== v0 汉字 %d / 框 %d / 均分 %.3f / 恰7字段 %d ==" %
               (v0["hanzi"], v0["items"], v0["mean_score"], v0["seven"]),
               "".join(i["text"] for i in rr["items"])[:1500], "",
               "== C1 汉字 %d / 段 %d / 均分 %.3f / 恰7字段 %d / 栏 %d ==" %
               (c1["hanzi"], c1["items"], c1["mean_score"], c1["seven"],
                pr["n_cols"]), ""]
        for c in pr["c1"]["columns"]:
            out.append("[栏 cx=%.0f 斜%.2f° 分%.2f] %s" %
                       (c["col_cx"], c["lean"], c["score"], c["text"][:120]))
        for h in pr["c1"]["horiz"]:
            out.append("[横框 分%.2f] %s" % (h["score"], h["text"][:120]))
        out += ["", "== C2 汉字 %d / 均分 %.3f / 拉直栏数 %d ==" %
                (c2["hanzi"], c2["mean_score"], pr["c2"]["n_straight"]), ""]
        for c in pr["c2"]["columns"]:
            out.append("[栏 cx=%.0f 斜%.2f° 分%.2f] %s" %
                       (c["col_cx"], c["lean"], c["score"], c["text"][:120]))
        with open(os.path.join(SMP, "p%04d.cmp.txt" % g1), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(out))
        print("p%04d  v0: %3d字 %.3f 7:%d | C1: %3d字 %.3f 7:%d | C2: %3d字 %.3f 7:%d 栏%d拉%d"
              % (g1, v0["hanzi"], v0["mean_score"], v0["seven"],
                 c1["hanzi"], c1["mean_score"], c1["seven"],
                 c2["hanzi"], c2["mean_score"], c2["seven"],
                 pr["n_cols"], pr["c2"]["n_straight"]), flush=True)
    tot = {k: {m: sum(r[k][m] for r in rows) for m in ("hanzi", "items", "seven")}
           for k in ("v0", "c1", "c2")}
    ms = {k: round(float(np.mean([r[k]["mean_score"] for r in rows])), 4)
          for k in ("v0", "c1", "c2")}
    summary = dict(pages=PAGES, total=tot, mean_score=ms, rows=rows)
    with open(os.path.join(OUT, "c_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("TOTAL hanzi v0=%d C1=%d C2=%d | seven v0=%d C1=%d C2=%d | mean_score v0=%.4f C1=%.4f C2=%.4f"
          % (tot["v0"]["hanzi"], tot["c1"]["hanzi"], tot["c2"]["hanzi"],
             tot["v0"]["seven"], tot["c1"]["seven"], tot["c2"]["seven"],
             ms["v0"], ms["c1"], ms["c2"]), flush=True)
    print("DONE -> work/c_eval_summary.json")


if __name__ == "__main__":
    main()
