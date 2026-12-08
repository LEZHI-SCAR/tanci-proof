# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 -> 机械校对版：全流程生成器 v2（字符级双头 + 韵文层）。

与 v1（build_lhm_teng.py）的关键差异
------------------------------------
v1 假设「OCR 行 = 单元，模型在单元末尾定标点」——这在《筆生花》
成立（那里有几何断句），但在誊印本**不成立**：

实测结构（probe_lhm_teng.py）：
  * 誊印本每行 = 原书**一竖列**；
  * 正文大字每列 **7 字** = 一句完整的七言韵句（23.4 万行在 7 字峰）；
  * 序言/小字每列 **12~20 字** = 一整列散文。

所以一列散文（20 字）必须**在列内**断成 2~3 句。
v1 只能给整列一个标点 => 散文会变成超长句。

v2 的做法（与《筆生花》统一到「字符级」）：
  1. 逐列收集汉字，形成**字符流**（同时记录每列的边界）；
  2. 字符级双头推理（punct_decide.char_probs_dual）：
       句界位置由**边界头**决定，标点类型由**类型头**决定；
  3. **韵文层**：7 字列本身是完整韵句，直接用体裁规则定标点
     （联内上句「，」下句「。」，配对判据见 tanci_rules.is_verse_pair）；
     韵文层的判定优先于模型（体裁是硬约束）；
  4. 散文部分用模型在列内的决策点断句，列末强制收句。

用法：
    python build_lhm_teng2.py base      # 阶段 1：制底
    python build_lhm_teng2.py punct     # 阶段 2：加标点
    python build_lhm_teng2.py all
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
TENG_DIR = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base.json")
REPORT = os.path.join(BASE, "logs", "build_lhm_teng2_report.json")

PAGE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", re.M)
NL = re.compile(r"\r\n|\r|\n")
HAN = re.compile(r"[一-鿿]")
RE_JUAN = re.compile(r"^第[0-9一二三四五六七八九十百零兩两〇]+卷$")
RE_BANXIN = re.compile(r"榴花[夢梦]")
NO_TEXT = "无识别文字"
VERSE_LEN = 7


def glob_txt():
    import glob
    return glob.glob(os.path.join(TENG_DIR, "*.txt"))


def classify_line(s):
    t = s.strip()
    if not t:
        return "skip", ""
    if NO_TEXT in t:
        return "skip", ""
    if re.fullmatch(r"[0-9〇○O\s]+", t):
        return "skip", ""
    if RE_JUAN.match(t):
        return "juan", t
    if RE_BANXIN.search(t) and len(t) <= 12:
        return "banxin", t
    if not HAN.search(t):
        return "skip", ""
    return "text", t


def stage_base():
    files = sorted(glob_txt(), key=lambda p: (len(os.path.basename(p)),
                                              os.path.basename(p)))
    pages = []
    stat = collections.Counter()
    t0 = time.time()
    for fp in files:
        bn = os.path.basename(fp)
        is_aux = "附册" in bn
        raw = NL.sub("\n", open(fp, encoding="utf-8", errors="replace").read())
        parts = PAGE.split(raw)
        for i in range(1, len(parts), 2):
            pno = int(parts[i])
            units, kinds = [], []
            for ln in parts[i + 1].split("\n"):
                k, t = classify_line(ln)
                stat[k] += 1
                if k in ("text", "juan"):
                    units.append(t)
                    # 规范化标记：t=正文列 / j=卷标记 / b=版心
                    kinds.append({"text": "t", "juan": "j"}[k])
            if not units:
                continue
            pages.append({"p": pno, "f": bn, "aux": is_aux,
                          "u": units, "k": kinds})
        if len(pages) % 6000 < 40:
            print("  %s: 累计 %d 页 (%.0fs)" % (bn[:22], len(pages),
                                                time.time() - t0), flush=True)
    os.makedirs(os.path.dirname(BASE_JSON), exist_ok=True)
    with open(BASE_JSON, "w", encoding="utf-8") as f:
        json.dump({"pages": pages}, f, ensure_ascii=False)
    print("底稿写入 %s" % BASE_JSON)
    print("  页数 %d，分类 %s，单元 %d"
          % (len(pages), dict(stat), sum(len(p["u"]) for p in pages)))


# ------------------------------------------------------------------ 阶段 2
def stage_punct(model_name, out, limit=0, bnd_thresh=None, density=None):
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    import tanci_rules
    from train_punct_bert import BertPunct, BERT_DIR

    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    if limit:
        pages = pages[:limit]
    print("底稿载入: %d 页" % len(pages))

    mdl = model_name
    if not os.path.isabs(mdl):
        mdl = os.path.join(BASE, "models", mdl)
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(mdl, map_location="cpu")
    if isinstance(sd, dict):
        for key in ("state", "model_state", "model"):
            if key in sd:
                sd = sd[key]
                break
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(int(os.environ.get("PUNCT_THREADS", "8")))
    print("标点模型: %s" % mdl)

    rules = tanci_rules.TanciRules()
    t0 = time.time()
    out_lines = []
    n_punct = 0
    n_verse = 0
    n_sent = 0
    cur_f = None

    # 把页按「册」聚合，保证同一册内连续推理（上下文连贯）
    by_file = collections.OrderedDict()
    for pg in pages:
        by_file.setdefault(pg["f"], []).append(pg)

    for fname, pgs in by_file.items():
        out_lines.append("")
        out_lines.append("【%s】" % fname.replace("_RapidOCRver_", "").replace(".txt", ""))
        # 收集该册的所有列
        cols = []          # [(text, kind)]
        for pg in pgs:
            for t, k in zip(pg["u"], pg["k"]):
                cols.append((t, k))
        # 字符流
        chars = []
        spans = []         # 每列 -> (起, 止)
        for t, k in cols:
            st = len(chars)
            chars.extend(HAN.findall(t))
            spans.append((st, len(chars) - 1, k))
        if not chars:
            continue
        # 字符级双头推理
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, chars, max_len=256, stride=224, batch=24)
        th = bnd_thresh
        if th is None:
            th = punct_decide.calibrate_threshold(tp, bp, target_density=density)
        print("  %s: %d 字, 边界阈值 %.2f" % (fname[:20], len(chars), th), flush=True)
        # 逐字决策（句界由边界头定，类型由类型头定）
        pred = punct_decide.decide(tp, bp, bnd_thresh=th)
        # 韵文层：7 字列 -> 完整韵句，列末必有标点
        # 先把连续的 7 字列配成联
        # **注意**：底稿 JSON 的列标记是规范化的 "t"（正文）/"j"（卷）/"b"（版心），
        # 早先这里写成 "text"/"juan"，导致韵文层与卷标记**一次都没生效**。
        is_seven = [(k in ("text", "t") and (en - st + 1) == VERSE_LEN)
                    for (st, en, k) in spans]
        pair_close = set()
        pair_open = set()
        i = 0
        n = len(spans)
        while i < n - 1:
            if is_seven[i] and is_seven[i + 1]:
                s1 = "".join(chars[spans[i][0]:spans[i][1] + 1])
                s2 = "".join(chars[spans[i + 1][0]:spans[i + 1][1] + 1])
                if rules.is_verse_pair(s1, s2):
                    pair_open.add(i)
                    pair_close.add(i + 1)
                    i += 2
                    continue
            i += 1
        # 输出：按列走，列内按 pred 切句；列末强制收句
        for ci, (st, en, k) in enumerate(spans):
            if k in ("juan", "j"):
                out_lines.append("".join(chars[st:en + 1]))
                continue
            if k in ("banxin", "b"):
                # 版心（书名/页码行）：原样保留，不进模型断句
                out_lines.append("".join(chars[st:en + 1]))
                continue
            if ci in pair_close or ci in pair_open:
                out_lines.append("".join(chars[st:en + 1]) +
                                 ("。" if ci in pair_close else "，"))
                n_punct += 1
                n_verse += 1
                n_sent += 1
                continue
            # 普通列：按模型在列内的决策点断句
            seg = []
            for p in range(st, en + 1):
                seg.append(chars[p])
                if p == en:
                    # 列末强制收句
                    if pred[p] > 0:
                        out_lines.append("".join(seg))
                        out_lines[-1] = out_lines[-1] + punct_decide.LABELS[pred[p]]
                    else:
                        out_lines.append("".join(seg) + "。")
                    seg = []
                    n_punct += 1
                    n_sent += 1
                elif pred[p] > 0:
                    out_lines.append("".join(seg) + punct_decide.LABELS[pred[p]])
                    seg = []
                    n_punct += 1
                    n_sent += 1
            if seg:
                out_lines.append("".join(seg) + "。")
                n_sent += 1
        if (time.time() - t0) % 60 < 5:
            print("    已用 %.0fs" % (time.time() - t0), flush=True)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("输出: %s" % out)
    print("  行数 %d，标点 %d，韵句 %d，句数 %d" %
          (len(out_lines), n_punct, n_verse, n_sent))

    # 质检
    import statistics
    lens = []
    for l in out_lines:
        if not l or l.startswith("【"):
            continue
        b = re.sub(r"[，。？！]", "", l)
        if b:
            lens.append(len(HAN.findall(b)))
    if lens:
        print("\n=== 质检 ===")
        print("  句长: 中位 %d 均值 %.2f 最长 %d 最短 %d"
              % (statistics.median(lens), statistics.mean(lens),
                 max(lens), min(lens)))
        h = collections.Counter(lens)
        print("  句长分布(前12): %s" % dict(sorted(h.items())[:12]))
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"pages": len(pages), "lines": len(out_lines),
                   "punct": n_punct, "verse": n_verse, "sent": n_sent,
                   "model": model_name}, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["base", "punct", "all"])
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--out", default=os.path.join(NEWBOOK, "榴花梦-李桂玉",
                                                  "榴花梦-機械校對版.txt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bnd", type=float, default=None)
    ap.add_argument("--density", type=float, default=None)
    args = ap.parse_args()
    if args.stage in ("base", "all"):
        stage_base()
    if args.stage in ("punct", "all"):
        stage_punct(args.model, args.out, args.limit, args.bnd, args.density)


if __name__ == "__main__":
    main()
