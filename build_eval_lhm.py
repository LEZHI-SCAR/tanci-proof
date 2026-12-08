# -*- coding: utf-8 -*-
"""
《榴花梦》大规模评测集构建。

用户判断：笔生花样本量太小，应以榴花梦三版对照为准，样本量足够大。

本脚本据此构建**三层评测集**：

  Tier A  晋江版（人工精校标点，简体）126 卷 ≈ 172 万字
          —— 零对齐成本；测「模型对弹词语法的掌握」
  Tier B  1998 版（印刷标点排印本）10 册 ≈ 490 万字
          —— 零对齐成本；测「模型对 OCR 噪声的鲁棒性」
          —— 注意：前几册含大量校勘说明（非弹词正文），需按卷标记切出正文
  Tier C  誊印全本（繁体影印 OCR，无标点）180 册 ≈ 380 万字
          —— 真实推理形态；金标准由晋江版经跨源对齐迁移而来

每层都产出：x(字符id) / y(标签，-100=不计入评测) / meta
标签语义与 pdata3/pdata6 完全一致：标点挂在它前一个汉字上。
"""
import os
import re
import sys
import json
import glob
import argparse
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {c: i for i, c in enumerate(LABELS)}
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def strip_pages(s):
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "", s)


def s2t(s):
    return CC.convert(s) if CC else s


def tokenize_labeled(s):
    """-> (字符流, 标签数组)。标点挂前一个字；标点字本身不入流。"""
    toks, labs = [], []
    for ch in s:
        if RE_PUNCT.match(ch):
            if toks:
                labs[-1] = L2I[ch]
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    return toks, labs


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


# ------------------------------------------------------------------ Tier A
def tier_a():
    """晋江版：人工精校标点。"""
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    fs = sorted(fs, key=_num)
    rows = []
    for p in fs:
        toks, labs = tokenize_labeled(read(p))
        if len(toks) < 800:
            continue
        rows.append({"name": os.path.basename(p),
                     "chars": "".join(toks),
                     "labels": np.array(labs, dtype=np.int64)})
    return rows


# ------------------------------------------------------------------ Tier B
RE_JUAN = re.compile(r"^\s*第([一二三四五六七八九十百零]+)卷\s*$")


def cn2int(s):
    if s == "十":
        return 10
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        hi = D.get(a, 1) if a else 1
        return hi * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        hi = D.get(a, 1) if a else 1
        lo = D.get(b, 0) if b else 0
        return hi * 10 + lo
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def tier_b():
    """1998 版：印刷标点排印本。需要剔除「校勘说明/序」等非正文。

    正文起点判定：全书第一个出现「第N卷」且其后跟随较大正文块的位置。
    简化策略：以「第N卷」行为界切段，段内若句末标点密度 > 20/千字则视为正文。
    """
    d = os.path.join(NEWBOOK, "榴花梦（1998版全十册）")
    fs = sorted(glob.glob(os.path.join(d, "*.txt")), key=_num)
    out = []
    for p in fs:
        s = strip_pages(read(p))
        # 逐行扫描，标记「第N卷」行
        lines = s.split("\n")
        marks = []
        for i, l in enumerate(lines):
            m = RE_JUAN.match(l)
            if m:
                marks.append((i, cn2int(m.group(1))))
        if not marks:
            continue
        # 段落 = 相邻卷标记之间
        for k, (i0, v0) in enumerate(marks):
            i1 = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
            block = "\n".join(lines[i0:i1])
            toks, labs = tokenize_labeled(block)
            if len(toks) < 800:
                continue
            han = sum(1 for c in toks if RE_HAN.match(c))
            sent = sum(1 for v in labs if v > 0)
            dens = sent / max(1, han) * 1000
            if dens < 20:
                continue          # 目次区，非正文
            out.append({"name": "%s#卷%d" % (os.path.basename(p), v0),
                        "chars": "".join(toks),
                        "labels": np.array(labs, dtype=np.int64)})
    return out


# ------------------------------------------------------------------ Tier C
def tier_c_files():
    d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "附册" not in os.path.basename(p)]
    return sorted(fs, key=_num)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["a", "b", "c"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", type=int, default=0,
                    help="留作测试的条目数（从末尾取）")
    args = ap.parse_args()

    if args.tier == "a":
        rows = tier_a()
    elif args.tier == "b":
        rows = tier_b()
    else:
        rows = tier_c_files()

    if args.tier != "c":
        # 拼成一条流；按 holdout 切尾部作测试
        all_chars, all_lab, spans = [], [], []
        pos = 0
        for r in rows:
            spans.append((r["name"], pos, pos + len(r["chars"])))
            all_chars.append(r["chars"])
            all_lab.append(r["labels"])
            pos += len(r["chars"])
        chars = "".join(all_chars)
        labels = np.concatenate(all_lab)

        if args.holdout > 0 and len(spans) > args.holdout:
            cut = spans[-args.holdout][1]
            tr_x, tr_y = chars[:cut], labels[:cut]
            te_x, te_y = chars[cut:], labels[cut:]
        else:
            tr_x, tr_y = chars, labels
            te_x = te_y = ""

        vocab = {"\n": 0}
        for c in tr_x:
            if c not in vocab:
                vocab[c] = len(vocab)
        xtr = np.array([vocab.get(c, 0) for c in tr_x], dtype=np.int32)
        ytr = np.array(tr_y, dtype=np.int64)
        # 测试集用同一词表；未知字记 -1（评测时跳过）
        xte = np.array([vocab.get(c, -1) for c in te_x], dtype=np.int32)
        yte = np.array(te_y, dtype=np.int64)
        if len(te_x):
            yte[xte < 0] = -100

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        np.savez_compressed(args.out, train_x=xtr, train_y=ytr,
                            test_x=xte, test_y=yte)
        with open(os.path.join(os.path.dirname(args.out),
                               os.path.basename(args.out) + ".vocab.json"),
                  "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False)
        meta = {"tier": args.tier, "entries": len(rows),
                "train_chars": len(tr_x), "test_chars": len(te_x),
                "vocab": len(vocab),
                "train_punct": int((ytr > 0).sum()),
                "test_punct": int((yte > 0).sum()),
                "spans": spans[-3:] if len(spans) > 3 else spans}
        with open(os.path.join(os.path.dirname(args.out),
                               os.path.basename(args.out) + ".meta.json"),
                  "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print("Tier %s: %d 条目，train %d 字（标点 %d），test %d 字（标点 %d），词表 %d"
              % (args.tier.upper(), len(rows), len(tr_x), int((ytr > 0).sum()),
                 len(te_x), int((yte > 0).sum()), len(vocab)))
        print("  -> %s" % args.out)


if __name__ == "__main__":
    main()
