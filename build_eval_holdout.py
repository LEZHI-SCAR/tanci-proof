# -*- coding: utf-8 -*-
"""《榴花梦》卷级留出协议 v2（基于跨版本对齐实测）。

实测结论（本轮 lhm_vol_align.py 得出，修正上一轮的猜测）
------------------------------------------------------
上一轮怀疑「1998 版与晋江版的卷号存在偏移」—— **不成立**。
内容级对齐显示：**晋江卷 N ≡ 1998 卷 N，卷号一一对应**。

  晋江卷 100 -> 1998 卷 v100 (79% 探针命中)
  晋江卷 126 -> 1998 卷 v126 (41%)
  晋江卷   1 -> 1998 卷 v1    (18%)
  1998 卷 1~126 全部能对上晋江卷（125 卷命中）

同时发现：**晋江版是节选本**
  晋江版共 126 卷，1998 版共 360 卷
  1998 版卷 127~360 **在晋江版里根本不存在**（占全书 65%）

留出协议 v2
-----------
  故事段 A（晋江卷 106~126 = 1998 卷 106~126，21 卷）
      -> evalA2_jjhold（晋江版）
      -> 训练源：晋江版与 1998 版**都排除**这 21 卷

  故事段 B（1998 卷 241~360，120 卷）
      -> evalB2_98hold（1998 版）
      -> 晋江版无此内容，故与 evalA2 **天然零重叠**
      -> 训练源：1998 版排除这 120 卷

这样两个评测集互不重叠，也都与训练源零重叠。
"""
import os
import re
import sys
import json
import glob
import argparse

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {c: i for i, c in enumerate(LABELS)}
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")


def cn2int(s):
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def tokenize_labeled(s):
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


def _save(out_path, rows):
    chars, labs, spans = [], [], []
    pos = 0
    for name, c, l in rows:
        spans.append((name, pos, pos + len(c)))
        chars.append(c)
        labs.append(l)
        pos += len(c)
    chars = "".join(chars)
    labs = np.concatenate(labs)
    vocab = {"\n": 0}
    for c in chars:
        if c not in vocab:
            vocab[c] = len(vocab)
    x = np.array([vocab[c] for c in chars], dtype=np.int32)
    y = labs.astype(np.int64)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, train_x=x, train_y=y,
                        test_x=np.array([], dtype=np.int32),
                        test_y=np.array([], dtype=np.int64))
    with open(out_path + ".vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    n_han = sum(1 for c in chars if RE_HAN.match(c))
    meta = {"entries": len(rows), "chars": len(chars), "vocab": len(vocab),
            "punct": int((y > 0).sum()),
            "density": round(100.0 * int((y > 0).sum()) / max(1, n_han), 3),
            "spans": spans}
    with open(out_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("%-22s %3d 条目 %8d 字  句界 %6d  密度 %.2f%%"
          % (os.path.basename(out_path), len(rows), len(chars),
             int((y > 0).sum()), meta["density"]))
    return meta


def build_v98_eval(vol_lo, vol_hi, out_path):
    rows = []
    for v in range(vol_lo, vol_hi + 1):
        p = os.path.join(BASE, "work", "lhm_v98_vols", "v%03d.txt" % v)
        if not os.path.exists(p):
            continue
        s = open(p, encoding="utf-8", errors="ignore").read()
        toks, labs = tokenize_labeled(s)
        if len(toks) < 500:
            continue
        rows.append(("v%03d" % v, "".join(toks),
                     np.array(labs, dtype=np.int64)))
    return _save(out_path, rows)


def build_jj_eval(vol_lo, vol_hi, out_path):
    rows = []
    for p in sorted(glob.glob(os.path.join(NEWBOOK, "榴花梦晋江版", "*.txt"))):
        m = re.match(r"^\d+_第([一二三四五六七八九十百零]+)卷\.txt$",
                     os.path.basename(p))
        if not m:
            continue
        v = cn2int(m.group(1))
        if not (vol_lo <= v <= vol_hi):
            continue
        s = open(p, encoding="utf-8", errors="ignore").read()
        toks, labs = tokenize_labeled(s)
        if len(toks) < 500:
            continue
        rows.append((os.path.basename(p), "".join(toks),
                     np.array(labs, dtype=np.int64)))
    return _save(out_path, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-lo", type=int, default=106)
    ap.add_argument("--a-hi", type=int, default=126)
    ap.add_argument("--b-lo", type=int, default=241)
    ap.add_argument("--b-hi", type=int, default=360)
    args = ap.parse_args()

    print("== 留出协议 v2（基于跨版本对齐：晋江卷N ≡ 1998卷N）==")
    print("   故事段 A：卷 %d~%d（两版同时排除）-> evalA2_jjhold"
          % (args.a_lo, args.a_hi))
    print("   故事段 B：1998 卷 %d~%d（晋江无此内容）-> evalB2_98hold"
          % (args.b_lo, args.b_hi))

    print("\n== 构建评测集 ==")
    build_jj_eval(args.a_lo, args.a_hi,
                  os.path.join(BASE, "work", "evalA2_jjhold.npz"))
    build_v98_eval(args.b_lo, args.b_hi,
                   os.path.join(BASE, "work", "evalB2_98hold.npz"))

    # ---- 排除清单 ----
    ex_v98 = sorted(set(range(args.a_lo, args.a_hi + 1)) |
                     set(range(args.b_lo, args.b_hi + 1)))
    ex_jj = list(range(args.a_lo, args.a_hi + 1))
    ex = {"v98": ex_v98, "jj": ex_jj,
          "story_A": [args.a_lo, args.a_hi],
          "story_B": [args.b_lo, args.b_hi],
          "note": "晋江卷N == 1998卷N（内容级对齐实测）；"
                  "晋江版为节选本（126/360 卷）"}
    with open(os.path.join(BASE, "work", "holdout_vols.json"), "w",
              encoding="utf-8") as f:
        json.dump(ex, f, ensure_ascii=False, indent=1)
    print("\n排除清单 -> work/holdout_vols.json")
    print("   v98 排除 %d 卷（%d~%d + %d~%d）"
          % (len(ex_v98), args.a_lo, args.a_hi, args.b_lo, args.b_hi))
    print("   jj  排除 %d 卷（%d~%d）"
          % (len(ex_jj), args.a_lo, args.a_hi))


if __name__ == "__main__":
    main()
