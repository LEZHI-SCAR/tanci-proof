# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 360 卷 -> 韵文句界监督数据。

实测依据（本轮新增）：
  1998 版（影印排印本）句均 6.99 字，7 字句占 96.29%，
      95.2% 的行是「4 句/行」，每行 4 句 × 7 字 = 28 字（半叶一列）。
  晋江版（人工精校）7 字句占 99.62%，句均 7.00 字。
  ==> 两版独立确认：**弹词韵句恒为 7 字**，句界 = 韵句边界。

  1998 版有 682,647 个句界，晋江版有 240,516 个 —— 合计 92.3 万个
  高置信句界标签，且 1998 版那部分**带原文上下文**（OCR 有噪声，
  但句界位置由印刷标点确定，比纯伪标签可靠得多）。

本脚本产出两套训练样本：
  A. v98_yunju  —— 1998 版 360 卷，标签 = 韵文句界（句末标 NONE，
                   句中/句末标点按原书，句子边界统一记为「句界」）
  B. jj_yunju   —— 晋江版 126 卷，人工精校，标签 = 原书标点（最高质量）

标签体系（沿用训练侧）：
  标点挂在它前一个汉字上。y=0 表示该字后**没有**句界。
  韵文句界（7 字句结束处）单独用 label 4 标记，
  以便区分「韵句界」与「现代句读」两类监督。

输出：work/lhm_yunju_v98.npz / work/lhm_yunju_jj.npz
"""
import os
import re
import glob
import sys
import json
import argparse
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？；：、]")

# 标签：0=NONE(无句界) 1=， 2=。 3=？ 4=！ 5=韵句界(7字句末)
LABELS = ["NONE", "，", "。", "？", "！", "YUN"]
L2I = {c: i for i, c in enumerate(LABELS)}

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def s2t(s):
    return CC.convert(s) if CC else s


def tokenize(text):
    """-> (字符流, 标签数组)。

    规则：
      - 汉字入流
      - 标点挂在前一个汉字上，标签 = 该标点的类别
      - 若某标点前的句长恰为 7（韵句），额外把标签设为 YUN(5)
        —— 但不能覆盖原有的标点类别，否则会丢失句型信息。
        折中：韵句界用「附加位」记录在 y 的高位。
    """
    toks, labs = [], []
    for ch in text:
        if RE_PUNCT.match(ch):
            if toks and ch in L2I:
                labs[-1] = L2I[ch]
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
    return toks, labs


def mark_yunju(toks, labs):
    """在 labs 上标记韵句界（位掩码 16）。"""
    n = len(toks)
    out = labs[:]
    for i in range(n):
        if labs[i] == 0:
            continue
        # 从上一个标点位置算起这一句的长度
        j = i - 1
        while j >= 0 and labs[j] == 0:
            j -= 1
        start = j + 1
        sent_len = i - start + 1
        if sent_len == 7:
            out[i] = labs[i] | 16
    return out


def save(path, chunks, holdout=0):
    vocab = {"\n": 0}
    for c in chunks["chars"]:
        if c not in vocab:
            vocab[c] = len(vocab)
    x = np.array([vocab[c] for c in chunks["chars"]], dtype=np.int32)
    y = np.array(chunks["labels"], dtype=np.int64)
    if holdout and len(chunks["chars"]) > holdout:
        cut = len(chunks["chars"]) - holdout
        trx, try_ = x[:cut], y[:cut]
        tex, tey = x[cut:], y[cut:]
    else:
        trx, try_ = x, y
        tex = tey = np.array([], dtype=np.int32)
    np.savez_compressed(path, train_x=trx, train_y=try_, test_x=tex, test_y=tey)
    vp = path.replace(".npz", ".vocab.json")
    with open(vp, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    return len(trx), len(tex)


def build_v98(exclude_vols=()):
    """1998 版 360 卷 -> 韵文句界监督。

    exclude_vols
        要**排除**的卷号集合（留出给评测集用，避免同卷泄漏）。
    """
    vdir = os.path.join(BASE, "work", "lhm_v98_vols")
    files = sorted(glob.glob(os.path.join(vdir, "v*.txt")))
    chars, labels = [], []
    nvol = 0
    nskip = 0
    for fp in files:
        v = int(re.search(r"v(\d+)\.txt$", fp).group(1))
        if v in exclude_vols:
            nskip += 1
            continue
        raw = s2t(read(fp))
        toks, labs = tokenize(raw)
        labs = mark_yunju(toks, labs)
        # 卷之间用 \n 分隔
        chars.extend(toks)
        labels.extend(labs)
        chars.append("\n")
        labels.append(0)
        nvol += 1
    print("   v98: 纳入 %d 卷，排除 %d 卷 %s"
          % (nvol, nskip, sorted(exclude_vols) if exclude_vols else ""))
    return {"chars": "".join(chars), "labels": labels}, nvol


def build_jj(exclude_vols=()):
    """晋江版 125 卷 -> 韵文句界监督。

    exclude_vols
        要排除的卷号（留出给评测集）。
    """
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    chars, labels = [], []
    nvol = 0
    nskip = 0
    for p in sorted(glob.glob(os.path.join(d, "*.txt")), key=_num):
        if "卷" not in os.path.basename(p):
            continue
        m = re.search(r"第([一二三四五六七八九十百零]+)卷", os.path.basename(p))
        if m and _cn2int(m.group(1)) in exclude_vols:
            nskip += 1
            continue
        raw = s2t(read(p))
        toks, labs = tokenize(raw)
        labs = mark_yunju(toks, labs)
        chars.extend(toks)
        labels.extend(labs)
        chars.append("\n")
        labels.append(0)
        nvol += 1
    print("   jj: 纳入 %d 卷，排除 %d 卷 %s"
          % (nvol, nskip, sorted(exclude_vols) if exclude_vols else ""))
    return {"chars": "".join(chars), "labels": labels}, nvol


def _cn2int(s):
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (_cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=200000)
    ap.add_argument("--exclude-v98", default="",
                    help="留出给评测集的 1998 版卷号（逗号分隔）")
    ap.add_argument("--exclude-jj", default="",
                    help="留出给评测集的晋江版卷号（逗号分隔）")
    ap.add_argument("--suffix", default="",
                    help="输出文件名后缀（用于区分留出协议版本）")
    args = ap.parse_args()

    ex_v98 = set(int(x) for x in args.exclude_v98.split(",") if x.strip())
    ex_jj = set(int(x) for x in args.exclude_jj.split(",") if x.strip())

    for tag, builder, out in (
        ("v98", lambda: build_v98(ex_v98),
         os.path.join(BASE, "work", "lhm_yunju_v98%s.npz" % args.suffix)),
        ("jj", lambda: build_jj(ex_jj),
         os.path.join(BASE, "work", "lhm_yunju_jj%s.npz" % args.suffix)),
    ):
        chunks, n = builder()
        ntr, nte = save(out, chunks, args.holdout)
        labels = chunks["labels"]
        base = collections.Counter(v & 0xF for v in labels)
        yun = sum(1 for v in labels if v & 16)
        print("=== %s : %d 卷, %d 字 ===" % (tag, n, len(chunks["chars"])))
        print("  train %d / test %d" % (ntr, nte))
        print("  标点分布:", {LABELS[k]: v for k, v in sorted(base.items())})
        print("  韵句界(7字句末) %d 处 (%.1f%%)" % (yun, yun * 100.0 / max(1, len(labels))))
        print("  -> %s" % out)


if __name__ == "__main__":
    main()
