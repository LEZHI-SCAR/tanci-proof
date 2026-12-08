# -*- coding: utf-8 -*-
"""B' 探针② 第一步：刻本「交付件字符位置 → 页图字格」映射管道。

原理：
  1) 从 books/yuchuanyuan/ocr/pNNNN.json 重建识别流（页升序，页内栏按 ox 降序
     = 竖排右→左，栏内自上而下）；
  2) 与交付件《玉釧緣-機械校對版》hanzi 流做锚链对齐（双侧唯一 4-gram + LIS，
     E-71/72 同方法）——交付件可能有少量修正/头尾说明，对齐容忍；
  3) equal 块内逐字建映射：kb_pos(交付件流) → (page, col_item_idx, char_idx)；
  4) 存 work/kbpos_map.npz + 报告。

复现：主环境 python build_kbpos_map.py
"""
import bisect
import glob
import json
import os
import re
from collections import Counter

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
KB_DELIV = r"D:\文稿夹\新书\玉釧緣-機械校對版.txt"
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan", "ocr")
HAN = re.compile(r"[\u4e00-\u9fff]")
N = 4


def rebuild_stream():
    """重建识别流。返回 (chars, refs)；chars[k] 第 k 字对应 refs[k]=(page,col,char)。"""
    chars, refs = [], []
    npages = 0
    for f in sorted(glob.glob(os.path.join(OCR_DIR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        page = d["page"]
        npages += 1
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])  # 右→左
        for ci, it in enumerate(cols):
            hs = HAN.findall(it.get("text", "") or "")
            for k, ch in enumerate(hs):
                chars.append(ch)
                refs.append((page, ci, k))
    return "".join(chars), refs, npages


def uniq4_index(s):
    c = Counter(s[i:i + N] for i in range(len(s) - N + 1))
    return {g: i for i in range(len(s) - N + 1)
            for g in (s[i:i + N],) if c[g] == 1}


def lis_chain(pairs):
    pairs = sorted(pairs)
    tails, idx_of, prev = [], [], []
    for k, (_a, b) in enumerate(pairs):
        p = bisect.bisect_left(tails, b)
        if p == len(tails):
            tails.append(b)
            idx_of.append(k)
            prev.append(idx_of[p - 1] if p else -1)
        else:
            tails[p] = b
            prev.append(idx_of[p - 1] if p else -1)
            idx_of[p] = k
    out, k = [], (idx_of[-1] if idx_of else -1)
    while k != -1:
        out.append(pairs[k])
        k = prev[k]
    return out[::-1]


def main():
    rec, refs, npages = rebuild_stream()
    print("重建流 %d 字（%d 页）" % (len(rec), npages))
    kb = "".join(HAN.findall(open(KB_DELIV, encoding="utf-8").read()))
    print("交付件流 %d 字" % len(kb))

    # 快速一致率预检
    n = min(len(rec), len(kb))
    same = sum(1 for i in range(0, n, 97) if rec[i] == kb[i])
    print("抽样逐位一致率 %.3f（步长97，%d 点）" % (same / max(1, n // 97), n // 97))

    u1 = uniq4_index(kb)
    u2 = uniq4_index(rec)
    both = set(u1) & set(u2)
    chain = lis_chain([(u1[g], u2[g]) for g in both])
    print("锚链 %d / %d = %.2f%%" % (len(chain), len(both),
                                     100.0 * len(chain) / max(1, len(both))))

    # equal 块内逐字映射（锚 4-gram 首字对齐，块内线性推进）
    A = [a for a, _ in chain]
    B = [b for _, b in chain]
    # 先做逐字精确对齐：沿锚链推进，块内若字符相同则直接映射
    mapping = np.full(len(kb), -1, dtype=np.int64)   # kb_pos -> rec_pos
    for k in range(len(chain) - 1):
        a1, b1 = chain[k]
        # 锚 4 字本身
        for t in range(N):
            if a1 + t < len(kb) and b1 + t < len(rec) and kb[a1 + t] == rec[b1 + t]:
                mapping[a1 + t] = b1 + t
        a2, b2 = chain[k + 1]
        da, db = a2 - a1 - N, b2 - b1 - N
        if da <= 0 or db <= 0:
            continue
        sd, sr = kb[a1 + N:a2], rec[b1 + N:b2]
        if sd == sr:                                  # 完全一致块：直接映射
            for t in range(len(sd)):
                mapping[a1 + N + t] = b1 + N + t
    head = min(A) if A else 0
    for t in range(N):
        if head + t < len(kb) and B[0] + t < len(rec) and kb[head + t] == rec[B[0] + t]:
            mapping[head + t] = B[0] + t
    cov = int((mapping >= 0).sum())
    print("映射覆盖 %d / %d = %.2f%%" % (cov, len(kb), 100.0 * cov / len(kb)))

    np.savez_compressed(
        os.path.join(BASE, "work", "kbpos_map.npz"),
        mapping=mapping,
        refs=np.array(refs, dtype=np.int64),       # rec_pos -> (page, col, char)
        meta=np.array([len(kb), len(rec), npages]))
    print("-> work/kbpos_map.npz")


if __name__ == "__main__":
    main()
