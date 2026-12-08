# -*- coding: utf-8 -*-
"""D-② 裁决结果 → 交付件：《玉钏缘·校記·模型裁决》。

输入：work/d_model_verdict_final.tsv（含 final_verdict / final_conf）
输出：
  1) work/d_verdict_by_juan.tsv   按卷汇总（挂到既有校记的卷节上）
  2) work/d_verdict_detail.tsv    逐条明细（卷号 + 位置 + 上下文 + 裁决 + 置信）
  3) work/玉釧緣-校記·模型裁决.txt  人读格式（按卷汇总 + 抽样条目）

上下文：从刻本侧新产物流取（rec_pos 域，与裁决同域 ⇒ 可靠）。
卷号：沿用既有双源校记的 juan 口径（work/ycy1987_dual_yiwen_detail.tsv）。
★ 两域**不同**（kb_pos 是整理本侧、rec_pos 是刻本侧）⇒ 不可直接换算；
  故卷号由「整理本侧位置」反查：先用对齐把 rec_pos 映射到整理本侧位置，
  再查 juan。映射缺失者归卷 0。
"""
import config_paths as _cfg
import argparse
import bisect
import csv
import difflib
import json
import os
import sys
from collections import Counter, OrderedDict

import opencc

BASE = _cfg.BASE
sys.path.insert(0, BASE)
import build_ft_dataset as BFD  # noqa: E402

DUAL = os.path.join(BASE, "work", "ycy1987_dual_yiwen_detail.tsv")
VERD = os.path.join(BASE, "work", "d_model_verdict_final.tsv")
OUT_DIR = os.path.join(BASE, "work")


def build_kb_index():
    """整理本侧 kb_pos → juan（取既有双源明细的 juan 字段）。"""
    m = {}
    with open(DUAL, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        ji = h.index("juan")
        pi = h.index("kb_pos")
        for x in r:
            if len(x) <= pi:
                continue
            try:
                p = int(x[pi])
            except ValueError:
                continue
            if p not in m:
                m[p] = int(x[ji])
    return m


def build_rec2kb():
    """刻本侧 rec_pos → 整理本侧 kb_pos（用与训练集同口径的对齐重建）。"""
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])
    N = BFD.N
    # 锚点区：rec_pos → np_pos（线性内插）
    anchors = [(a, b) for (a, b) in chain]
    rec2kb = {}
    for k in range(len(anchors) - 1):
        (a1, b1), (a2, b2) = anchors[k], anchors[k + 1]
        span = max(1, a2 - a1)
        for t in range(a1, a2):
            rec2kb[t] = b1 + int(round((t - a1) * (b2 - b1) / span))
    return rec, rec2kb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-txt", default=os.path.join(
        OUT_DIR, "玉釧緣-校記·模型裁决.txt"))
    a = ap.parse_args()

    print("载入裁决结果...", flush=True)
    rows = []
    with open(VERD, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        for x in r:
            rows.append(x)
    I = lambda k: h.index(k)
    print("  %d 条" % len(rows), flush=True)

    print("重建对齐（rec_pos → kb_pos）...", flush=True)
    rec, rec2kb = build_rec2kb()
    print("  锚点 %d，覆盖刻本位置 %d" % (len(rec2kb), len(rec2kb)), flush=True)

    kb2juan = build_kb_index()
    print("  整理本→卷 索引 %d 条" % len(kb2juan), flush=True)

    # 明细
    det_path = os.path.join(OUT_DIR, "d_verdict_detail.tsv")
    per_juan = OrderedDict()
    per_juan_cnt = Counter()
    with open(det_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["juan", "rec_pos", "kb_pos", "dc", "np", "argmax",
                    "margin", "verdict", "conf", "kb_ctx"])
        for x in rows:
            rp = int(x[I("rec_pos")])
            kb = rec2kb.get(rp, -1)
            juan = kb2juan.get(kb, 0)
            v = x[I("final_verdict")]
            conf = x[I("final_conf")]
            s, e = max(0, rp - 5), min(len(rec), rp + 6)
            ctx = rec[s:e]
            per_juan_cnt[(juan, v)] += 1
            per_juan.setdefault(juan, []).append((rp, x[I("dc")], x[I("nc")],
                                                 x[I("argmax")], v, conf, ctx))
            w.writerow([juan, rp, kb, x[I("dc")], x[I("nc")], x[I("argmax")],
                        x[I("margin")], v, conf, ctx])
    print("  逐条明细 -> %s" % det_path, flush=True)

    # 按卷汇总
    sum_path = os.path.join(OUT_DIR, "d_verdict_by_juan.tsv")
    with open(sum_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["juan", "n", "裁决", "刻讹整正", "整讹刻正", "倾向参考", "待人工"])
        for j in sorted(per_juan):
            items = per_juan[j]
            c = Counter(it[4] for it in items if it[5] == "裁决")
            cc = Counter(it[5] for it in items)
            w.writerow([j, len(items), c["刻讹整正"] + c["整讹刻正"],
                        c["刻讹整正"], c["整讹刻正"],
                        cc["倾向参考"], cc["待人工"]])
    print("  按卷汇总 -> %s" % sum_path, flush=True)

    # 人读格式
    lines = []
    lines.append("《玉钏缘》校記 · 模型裁決（字形證據）")
    lines.append("=" * 62)
    lines.append("")
    lines.append("【裁決方法】")
    lines.append("　· 對象：刻本（《新刻玉釧緣全傳》，新產物域 books/yuchuanyuan_ft）"
                 "與 1987 整理本之間的**真異文候選**（純簡繁差已剔除）；")
    lines.append("　· 證據：把刻本**單字格**裁出（與 OCR 訓練集完全同口徑），"
                 "送通用 OCR 基線（v4）辨識，")
    lines.append("　　再以 **CTC 強制對齊單字打分**比較「字形更像刻本原字還是整理本正字」；")
    lines.append("　· 裁決口徑：**僅 argmax 命中 dc 或 nc 者為裁決**"
                 "（人工目視複核 12/12 通過）；")
    lines.append("　　argmax 讀出第三字者判為**傾向參考**（方向由連續分給出，"
                 "但不作為裁決依據）；")
    lines.append("　　兩者皆非者**待人工／LLM**。")
    lines.append("")
    lines.append("【三類裁決的含義】")
    lines.append("　· **刻訛整正**：字形更像整理本正字 ⇒ 整理本此處為正、刻本為訛；")
    lines.append("　· **整訛刻正**：字形更像刻本原字 ⇒ 刻本此處為正、整理本為訛；")
    lines.append("　· **待人工**：字形不可判 ⇒ 交人工或 LLM 裁決。")
    lines.append("")
    total = len(rows)
    cc = Counter(x[I("final_conf")] for x in rows)
    cv = Counter(x[I("final_verdict")] for x in rows)
    lines.append("【總計】裁決 %d 條（刻訛整正 %d／整訛刻正 %d）"
                 "｜傾向參考 %d ｜待人工 %d"
                 % (cv["刻讹整正"] + cv["整讹刻正"], cv["刻讹整正"], cv["整讹刻正"],
                    cc["倾向参考"], cc["待人工"]))
    lines.append("")
    lines.append("【按卷統計】")
    lines.append("　卷｜總數｜裁決｜刻訛整正｜整訛刻正｜傾向參考｜待人工")
    for j in sorted(per_juan):
        items = per_juan[j]
        c = Counter(it[4] for it in items if it[5] == "裁决")
        cfc = Counter(it[5] for it in items)
        lines.append("　第%d卷｜%d｜%d｜%d｜%d｜%d｜%d"
                     % (j, len(items), c["刻讹整正"] + c["整讹刻正"],
                        c["刻讹整正"], c["整讹刻正"],
                        cfc["倾向参考"], cfc["待人工"]))
    lines.append("")
    lines.append("【逐卷抽樣條目（每卷至多 6 條裁決 + 4 條待人工）】")
    for j in sorted(per_juan):
        items = per_juan[j]
        dec = [it for it in items if it[5] == "裁决"]
        man = [it for it in items if it[5] == "待人工"]
        lines.append("")
        lines.append("── 第%d卷 ──" % j)
        for rp, dc, np_, am, v, cf, ctx in dec[:6]:
            lines.append("　· 刻「%s」↔整理本「%s」｜OCR讀作「%s」⇒ **%s**"
                         % (dc, np_, am, v))
            lines.append("　　刻本上下文：%s" % ctx)
        for rp, dc, np_, am, v, cf, ctx in man[:4]:
            lines.append("　· 刻「%s」↔整理本「%s」｜OCR讀作「%s」⇒ **待人工**"
                         % (dc, np_, am))
            lines.append("　　刻本上下文：%s" % ctx)
    lines.append("")
    lines.append("【說明】本卷只提供**字形層面的證據**，不直接改動正文；")
    lines.append("　「待人工／LLM」類必須由人工或 LLM 依上下文裁決後方可入正式校記。")
    lines.append("　逐條明細（含卷號、位置、上下文）見 work/d_verdict_detail.tsv。")
    with open(a.out_txt, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("  人读格式 -> %s" % a.out_txt, flush=True)


if __name__ == "__main__":
    main()
