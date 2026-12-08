# -*- coding: utf-8 -*-
"""构建**无泄漏**的《再生缘》评测集。

问题
----
`evalF_simp` / `evalF_trad` / `evalF_zaiyiyuan` 三个评测集全部来自
`D:\文稿夹\新书\再生缘-陈端生.txt`，而本轮新增的训练源
`zyy_chen_simp` / `zyy_chen_trad` **也是同一本书**
（build_zyy_chen.py 从同一个文件切正文段）。

卷级实测（audit_leak_vol.py）：evalF 与再生缘源重叠 **55.8%** —— 
这三���评测集在 p10 之后**不能再用**（绝对值不可信）。

解法
----
从陈端生精校本中切出一段**不进入训练源**的连续文本作评测集。
具体做法：
  1. 训练源取**前 80 回**（或按字符位置的前 88%）；
  2. 评测集取**后 12%**（末尾若干回），这段**完全不进训练**。

这样得到 evalG_chen_hold：与训练源同书、同体例、同人工标点，
但**零重叠**，是《再生缘》体例上最干净的评测集。

另外提供繁简两个版本（evalG_simp / evalG_trad），
用于重新做「繁简 A/B」——这一次的 A/B 才是无泄漏的。
"""
import os
import re
import json
import argparse
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
CHEN = r"D:\文稿夹\新书\再生缘-陈端生.txt"
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {c: i for i, c in enumerate(LABELS)}
RE_HAN = re.compile(r"[一-鿿]")
PUNCT_MAP = {"，": 1, "。": 2, "？": 3, "！": 4, "：": 1, "；": 1, "、": 1}
RE_HUI_TITLE = re.compile(r"^第[0-9一二三四五六七八九十百零]+回")

try:
    import opencc
    _cc = opencc.OpenCC("t2s")
    _ct = opencc.OpenCC("s2t")
except Exception:
    _cc = _ct = None


def s2t(s):
    return _ct.convert(s) if _ct else s


def read(p):
    return open(p, encoding="utf-8", errors="replace").read()


def tokenize(text):
    toks, labs = [], []
    for ch in text:
        if ch in PUNCT_MAP:
            if toks:
                labs[-1] = PUNCT_MAP[ch]
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
    return toks, labs


def split_by_hui(s):
    """按「第N回」把正文切成回，返回 [(回号, 该回正文)]。"""
    lines = s.split("\n")
    out = []
    cur_no, cur = None, []
    started = False
    for l in lines:
        t = l.strip()
        m = RE_HUI_TITLE.match(t)
        if m:
            if cur_no is not None:
                out.append((cur_no, "\n".join(cur)))
            cur_no, cur = m.group(0), []
            started = True
            continue
        if started and t:
            cur.append(t)
    if cur_no is not None:
        out.append((cur_no, "\n".join(cur)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-hui", type=int, default=8,
                    help="末尾留出多少回作评测集（不进训练）")
    ap.add_argument("--out-prefix", default="evalG_chen")
    args = ap.parse_args()

    raw = read(CHEN)
    hui = split_by_hui(raw)
    print("正文共 %d 回" % len(hui))
    if len(hui) < 20:
        raise SystemExit("回数过少：%d" % len(hui))

    train_hui = hui[:-args.hold_hui]
    eval_hui = hui[-args.hold_hui:]
    print("训练用 %d 回，评测留出 %d 回：%s ~ %s"
          % (len(train_hui), len(eval_hui),
             eval_hui[0][0], eval_hui[-1][0]))

    for tag, conv in (("simp", "keep"), ("trad", "s2t")):
        chars, labs = [], []
        for _no, body in eval_hui:
            t = body
            if conv == "s2t":
                t = s2t(t)
            tk, lb = tokenize(t)
            if not tk:
                continue
            chars.extend(tk)
            labs.extend(lb)
            chars.append("\n")
            labs.append(0)
        chars = "".join(chars)
        labs = np.array(labs, dtype=np.int64)
        p = os.path.join(BASE, "work", "%s_%s.npz" % (args.out_prefix, tag))
        np.savez_compressed(p, chars=np.array(chars, dtype=object), y=labs)
        n_han = sum(1 for c in chars if RE_HAN.match(c))
        print("%-18s %8d 字  汉字 %7d  句界 %6d  密度 %.2f%%"
              % (os.path.basename(p), len(chars), n_han, int((labs > 0).sum()),
                 100.0 * int((labs > 0).sum()) / max(1, n_han)))
        meta = {"hui": [no for no, _ in eval_hui], "chars": len(chars),
                "punct": int((labs > 0).sum()), "tag": tag}
        with open(p + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)

    # 训练侧同步：把留出回从 zyy_chen 源里剔除
    hold_no = set(no for no, _ in eval_hui)
    print("\n[训练侧] 需从 zyy_chen 源剔除的回: %s" % sorted(hold_no))
    print("  -> 由 build_zyy_chen.py --exclude-hui 实现（下一步）")


if __name__ == "__main__":
    main()
