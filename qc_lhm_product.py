# -*- coding: utf-8 -*-
"""**成品质检** —— 《榴花梦》校订本 + 校记 的交付前验收。

四项检查
--------
① **七言率**：正文行中「7 汉字 + 1 标点」的比例（韵文体例）
② **标点完整率**：正文行以标点收尾的比例（断句是否落地）
③ **卷级独立校验**：校订本正文的「第X卷」标记序列是否与 1998 侧**完全一致**
   —— 这是不依赖对齐表的**独立**校验：若对齐有系统性错位，卷标位置必然错乱
④ **校记抽样**：从【一】高可信异文里抽若干条，核对上下文自洽性

跑法（环境 A）：
  D:/Python/Python314/python.exe qc_lhm_product.py
"""
import config_paths as _cfg
import os
import re
import sys
import json
import random
import argparse
import collections

import numpy as np

BASE = _cfg.BASE
OUTDIR = os.path.join(_cfg.NEWBOOK, r"榴花梦-李桂玉")
HAN = re.compile(r"[\u3400-\u9fff]")
PUNCT = "，。？！；：、…—「」『』《》〈〉（）"
RE_VOLMARK = re.compile(r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
                        r"壹贰叁肆伍陆柒捌玖拾佰仟]*卷$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", default=os.path.join(OUTDIR, "榴花梦-校訂本.txt"))
    ap.add_argument("--log", default=os.path.join(OUTDIR, "榴花梦-校記.txt"))
    ap.add_argument("--n-sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--diff", default=os.path.join(OUTDIR, "榴花梦-全量差異表.tsv"),
                    help="全量差异表 TSV —— 用于重复计数校验")
    a = ap.parse_args()

    print("=" * 78)
    print("成品质检")
    print("=" * 78)

    # ---------- ① ② 正文行体例 ----------
    n_line = n_han7 = n_punct_end = n_blank = 0
    n_head = 0
    in_preface = False
    volmarks = []
    cur_vol = None
    body_lens = collections.Counter()
    with open(a.txt, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s.strip():
                n_blank += 1
                continue
            if in_preface:
                # 【體例】说明段的续行（缩进行）不算正文
                if s.startswith("【") and s.endswith("】"):
                    in_preface = False
                    n_head += 1
                    continue
                else:
                    continue
            elif s.startswith("【體例】"):
                in_preface = True
                continue
            elif s.startswith("【") and s.endswith("】"):
                n_head += 1
                continue
            n_line += 1
            h = HAN.findall(s)
            body_lens[len(h)] += 1
            if len(h) == 7:
                n_han7 += 1
            if s and s[-1] in PUNCT:
                n_punct_end += 1
            t = "".join(h)
            if RE_VOLMARK.match(t):
                volmarks.append((n_line, t))
    print("\n① 七言率")
    print("   正文行 %d（另册首标记 %d 行、空行 %d）" % (n_line, n_head, n_blank))
    print("   7 汉字行 %d / %d = **%.2f%%**" % (n_han7, n_line, 100.0 * n_han7 / max(1, n_line)))
    print("   行长分布 top10：%s" % body_lens.most_common(10))

    print("\n② 标点完整率")
    print("   以标点收尾 %d / %d = **%.2f%%**"
          % (n_punct_end, n_line, 100.0 * n_punct_end / max(1, n_line)))

    # ---------- ③ 卷级独立校验 ----------
    print("\n③ 卷级独立校验（不依赖对齐表）")
    sys.path.insert(0, BASE)
    from lhm_align_line import load_v98_verses
    import opencc
    _t2s = opencc.OpenCC("t2s")
    verses = load_v98_verses(verbose=False)

    def norm_volmark(s):
        """卷标归一：只留汉字 + 转简体，避免繁简字形造成假失配。"""
        return _t2s.convert("".join(HAN.findall(s))).strip()

    v98_marks = [norm_volmark(v[1]) for v in verses if RE_VOLMARK.match(v[1].strip())]
    prod_marks = [norm_volmark(b[1]) for b in volmarks]
    print("   1998 侧卷标 %d 条；校订本卷标 %d 条" % (len(v98_marks), len(prod_marks)))
    same = (len(v98_marks) == len(prod_marks)
            and all(a_ == b_ for a_, b_ in zip(v98_marks, prod_marks)))
    if same:
        print("   ⇒ **卷标序列逐条完全一致 ✓**（对齐未发生系统性错位）")
    else:
        n_diff = 0
        first_bad = None
        for i, (x, y) in enumerate(zip(v98_marks, prod_marks)):
            if x != y:
                n_diff += 1
                if first_bad is None:
                    first_bad = (i, x, y)
        msg = "   ⇒ 不一致 ✗  条数差 %d" % (len(v98_marks) - len(prod_marks))
        if first_bad:
            msg += "，首个不同：序号 %d，1998「%s」vs 校订本「%s」" % first_bad
        print(msg)

    # ---------- ③b 韵句总数独立校验 ----------
    print("\n③b 韵句总数独立校验")
    print("   1998 侧韵句 %d 条；校订本正文行 %d 行" % (len(verses), n_line))
    print("   ⇒ %s" % ("一致 ✓" if len(verses) == n_line else
                      "不一致 ✗ 差 %d 行" % (n_line - len(verses))))

    # ---------- ③c 底本逐行恒等校验（最强保证） ----------
    print("\n③c 底本逐行恒等校验（正文 ≡ 1998 底本繁体化）")
    import opencc
    _s2t = opencc.OpenCC("s2t")
    exp = []
    for v in verses:
        t = "".join(_s2t.convert(c) for c in v[1])
        exp.append(t + (v[2] if len(v) > 2 else ""))
    n_diff_lines = 0
    first = None
    with open(a.txt, encoding="utf-8") as f:
        got = []
        in_pf = False
        for line in f:
            s = line.rstrip("\n")
            if not s.strip():
                continue
            if in_pf:
                if s.startswith("【") and s.endswith("】"):
                    in_pf = False
                continue
            if s.startswith("【體例】"):
                in_pf = True
                continue
            if s.startswith("【") and s.endswith("】"):
                continue
            got.append(s)
    for i, (g, e) in enumerate(zip(got, exp)):
        if g != e:
            n_diff_lines += 1
            if first is None:
                first = (i, g, e)
    if len(got) == len(exp) and n_diff_lines == 0:
        print("   正文 %d 行与底本逐行**完全相同** ✓（底本零污染）" % len(exp))
    else:
        msg = "   ✗ 行数 %d vs %d，不同行 %d" % (len(got), len(exp), n_diff_lines)
        if first:
            msg += "；首个不同：第 %d 行，正文「%s」vs 底本「%s」" % first
        print(msg)

    # ---------- ③d 长行切分独立校验 ----------
    print("\n③d 长行切分独立校验（切分不得改动底本）")
    sp = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
    if not os.path.exists(sp):
        print("   未找到切分表 %s → 跳过" % sp)
    else:
        sz = np.load(sp)
        s_v = sz["spl_v"].astype(np.int64)
        s_ri = sz["spl_ri"].astype(np.int64)
        s_off = sz["spl_off"].astype(np.int64)
        # 切出的韵句：去重后应全部落在 [0, n_v)
        uv = np.unique(s_v)
        oob = int(((uv < 0) | (uv >= len(verses))).sum())
        # 切分认领的韵句（si≥1）必须**不是**原对齐表已认领的韵句
        al = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz"))
        v2row = al["v2row"]
        # 重建每行的段序：同一行内按起点排序
        order = np.lexsort((s_off[:, 0], s_ri))
        s_ri2, s_v2 = s_ri[order], s_v[order]
        seg_idx = np.zeros(len(s_ri2), dtype=np.int64)
        cur = -1
        k = 0
        for i in range(len(s_ri2)):
            if s_ri2[i] != cur:
                cur = s_ri2[i]
                k = 0
            seg_idx[i] = k
            k += 1
        later = s_v2[seg_idx >= 1]
        dup = int((v2row[later] >= 0).sum())
        print("   切分表：%d 行 / %d 段；切出韵句 %d 个（去重）"
              % (len(np.unique(s_ri)), len(s_v2), len(uv)))
        print("   越界韵句（V 超出 [0,%d)）：%d %s"
              % (len(verses), oob, "✓" if oob == 0 else "✗"))
        print("   与原对齐表抢占的韵句：%d %s"
              % (dup, "✓" if dup == 0 else "✗ 存在抢占"))
        # ★ 最强校验：切分段认领的韵句，其**正文行**必须与底本一致
        #   （切分只许进校记，不许改正文）
        bad = 0
        checked = 0
        for i in range(len(s_v2)):
            if seg_idx[i] < 1:
                continue
            v = int(s_v2[i])
            if v < 0 or v >= len(got):
                continue
            checked += 1
            if got[v] != exp[v]:
                bad += 1
        print("   切分认领韵句 %d 条，其正文行与底本一致：%d %s"
              % (checked, checked - bad, "✓（底本零污染）" if bad == 0 else "✗ %d 行不符" % bad))
        # ★ 自洽性：首段韵句必须 == 原对齐表认领的韵句；段边界必须连续
        row2v = al["row2v"]
        n_seg_self = n_seg_mismatch = 0
        n_start0 = n_contig = 0
        by_row = collections.OrderedDict()
        for i in range(len(s_ri2)):
            by_row.setdefault(int(s_ri2[i]), []).append(i)
        for ri, idxs in by_row.items():
            idxs.sort(key=lambda i: s_off[i][0])
            n_seg_self += 1
            if int(s_off[idxs[0]][0]) == 0:
                n_start0 += 1
            prev_end = None
            okc = True
            for i in idxs:
                a0, a1 = int(s_off[i][0]), int(s_off[i][1])
                if prev_end is not None and a0 != prev_end:
                    okc = False
                prev_end = a1
            if okc:
                n_contig += 1
            if int(s_v2[idxs[0]]) != int(row2v[ri]):
                n_seg_mismatch += 1
        print("   首段韵句 == 原对齐认领韵句：%d / %d %s"
              % (n_seg_self - n_seg_mismatch, n_seg_self,
                 "✓" if n_seg_mismatch == 0 else "✗ %d 行不符" % n_seg_mismatch))
        print("   首段从行首起、段间连续：%d / %d 行 %s"
              % (min(n_start0, n_contig), n_seg_self,
                 "✓" if n_start0 == n_contig == n_seg_self else "✗"))

    # ---------- ③e 差异表重复计数校验（不依赖校记） ----------
    print("\n③e 全量差异表 重复计数校验")
    if not os.path.exists(a.diff):
        print("   未找到差异表 %s → 跳过" % a.diff)
    else:
        by_kind = collections.defaultdict(list)
        n_rows = 0
        with open(a.diff, encoding="utf-8") as f:
            f.readline()          # 表头
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3:
                    continue
                n_rows += 1
                by_kind[p[0]].append(int(p[1]))
        print("   差异表 %d 行，类型：%s"
              % (n_rows, {k: len(v) for k, v in sorted(by_kind.items())}))
        # ① 同一类型内，同一 V 号不得重复（否则是重复计数）
        for k, vs in sorted(by_kind.items()):
            n_dup = len(vs) - len(set(vs))
            print("   %-14s V 号唯一：%d / %d %s"
                  % (k, len(set(vs)), len(vs),
                     "✓" if n_dup == 0 else "✗ 重复 %d" % n_dup))
        # ② 「切分·」与「非切分」两类不应占用同一韵句
        base = set(by_kind.get("单字替换", [])) | set(by_kind.get("多字差异", []))
        seg = set(by_kind.get("切分·单字替换", [])) | set(by_kind.get("切分·多字差异", []))
        ov = base & seg
        print("   切分类与整行类占用同一韵句：%d %s"
              % (len(ov), "✓" if not ov else "✗ %d 个（如 %s）" % (len(ov), sorted(ov)[:5])))

    # ---------- ④ 校记抽样 ----------
    print("\n④ 校记【一】抽样（正／誊全文，差异位）")
    hi = []
    in_hi = False
    with open(a.log, encoding="utf-8") as f:
        for line in f:
            if line.startswith("【一】"):
                in_hi = True
                continue
            if in_hi and line.startswith("【"):
                break
            if in_hi and line.startswith("  V"):
                hi.append(line.rstrip("\n"))
    print("   【一】共 %d 条，抽样 %d 条：" % (len(hi), min(a.n_sample, len(hi))))
    random.seed(a.seed)
    for s in random.sample(hi, min(a.n_sample, len(hi))):
        print("   %s" % s)

    # ---------- ⑤ 校记结构 ----------
    print("\n⑤ 校记分段")
    with open(a.log, encoding="utf-8") as f:
        for line in f:
            if line.startswith("【"):
                print("   %s" % line.rstrip())


if __name__ == "__main__":
    main()
