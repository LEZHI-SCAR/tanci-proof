# -*- coding: utf-8 -*-
"""弹词体例分析：句长分布 / 联句结构 / 标点密度。

为什么要做这个
--------------
上一轮判断「《榴花梦》晋江版是最贴近《筆生花》的同体裁参照」，
在核对句长分布后发现**该判断需要修正**：

    verse_ratio 里 `c.get(7)` 统计的是「标点之间的 NONE token 数」，
    即 **句长 − 1**，所以它其实是「八言句占比」。
    真实句长 = 间隔 + 1。

实测结论：
    《榴花梦》晋江版   间隔6 占 99.8%  ->  真实七言
    《再生缘》         间隔7 占  2.0%  ->  真实八言
    《筆生花》精校本   间隔7 占  2.4%  ->  真实八言

也就是说 **《榴花梦》是七言弹词，而目标书《筆生花》是八言弹词**。
联句结构不同（7+7 vs 8+8），模型若只用七言语料训练，
遇到八言目标会失配 —— 这正是本脚本要量化的东西。

输出
----
    work/tanci_metrics.json
"""
import os
import re
import sys
import json
import glob
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import prep_punct_data6 as P

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"

TARGETS = [
    ("榴花梦晋江版", r"榴花梦晋江版\*.txt"),
    ("榴花梦1998版", r"榴花梦（1998版全十册）\*.txt"),
    ("再生缘", r"再生缘-陈端生.txt"),
    ("笔生花精校本", None),
    ("笔生花机械校对版", None),
]


def sentence_lengths(toks, labs):
    """返回真实句长列表（间隔 + 1）。"""
    lens = []
    cur = 0
    for v in labs:
        if v > 0:
            lens.append(cur + 1)
            cur = 0
        else:
            cur += 1
    if cur:
        lens.append(cur)
    return lens


def analyze(name, texts):
    all_lens = []
    n_sent = 0
    n_comma = 0
    n_tok = 0
    n_period = 0
    for s in texts:
        t, l = P.encode(P.norm_text(s))
        if not t:
            continue
        n_tok += len(t)
        all_lens.extend(sentence_lengths(t, l))
        for v in l:
            if v == 1:
                n_comma += 1
            elif v == 2:
                n_period += 1
    c = collections.Counter(all_lens)
    n = len(all_lens)
    top = c.most_common(12)
    # 七言/八言占比
    p7 = c[7] / max(1, n)
    p8 = c[8] / max(1, n)
    p5 = c[5] / max(1, n)
    # 联句：逗号 + 句号 相邻 -> (7,7) 或 (8,8)
    return {
        "name": name,
        "tokens": n_tok,
        "sentences": n,
        "avg_len": round(n_tok / max(1, n), 2),
        "p7": round(p7, 4),
        "p8": round(p8, 4),
        "p5": round(p5, 4),
        "comma_ratio": round(n_comma / max(1, n), 4),
        "period_ratio": round(n_period / max(1, n), 4),
        "top_lens": top,
    }


def main():
    out = []

    # ---- 榴花梦晋江版 ----
    for label, pat in TARGETS:
        if pat is None:
            continue
        files = sorted(glob.glob(os.path.join(SRC, pat.replace("\\", os.sep))))
        texts = []
        for p in files:
            bn = os.path.basename(p)
            if "全文" in bn or bn == "目录.txt":
                continue
            texts.append(P._read(p))
        if texts:
            out.append(analyze(label, texts))

    # ---- 再生缘 ----
    p = os.path.join(SRC, "再生缘-陈端生.txt")
    if os.path.exists(p):
        out.append(analyze("再生缘", [P._read(p)]))

    # ---- 笔生花精校本（金标准）----
    g = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
    if os.path.exists(g):
        out.append(analyze("笔生花精校本(第八回前? 第七回)", [P._read(g)]))

    # ---- 笔生花机械校对版（成品）----
    prod = os.path.join(SRC, "繡像筆生花-邱心如", "繡像筆生花-機械校對版.txt")
    if os.path.exists(prod):
        out.append(analyze("筆生花機械校對版(現成品)", [P._read(prod)]))

    print("%-26s %9s %8s %8s %7s %7s %7s %8s" %
          ("语料", "tokens", "句数", "均长", "七言%", "八言%", "五言%", "逗号%"))
    for r in out:
        print("%-26s %9d %8d %8.2f %6.1f%% %6.1f%% %6.1f%% %7.1f%%" %
              (r["name"][:25], r["tokens"], r["sentences"], r["avg_len"],
               r["p7"] * 100, r["p8"] * 100, r["p5"] * 100, r["comma_ratio"] * 100))
        print("      句长 top: %s" % r["top_lens"])

    with open(os.path.join(BASE, "work", "tanci_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n已写 work/tanci_metrics.json")


if __name__ == "__main__":
    main()
