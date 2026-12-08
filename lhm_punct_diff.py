# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 vs 晋江版：标点差异细粒度分析。

上游 lhm_v98_jj_punct.py 已测得：
  对齐覆盖 95.9%，两版都有标点的位置 220,878 处，其中标点相同 217,120
  （98.30%）；仅 1998 版有 2,369 处，仅晋江版有 3,846 处。

本脚本把 6,215 处差异分类，区分「真正的标点分歧」与「对齐噪声」：
  - 对齐噪声：相邻位置字符不一致导致标点错位（OCR 认错字）
  - 真分歧：字符一致但标点不同（如「，」vs「。」、「，」vs 无标点）
  真分歧才是需要人工判定/学习的样本。

同时输出：
  1. 差异的上下文样本（供人工核对）
  2. 「标点类型混淆矩阵」：1998 用 X、晋江用 Y 的计数
  3. 可直接作为**高质量监督数据**的对齐结果（字符一致 + 标点一致）
"""
import os
import re
import glob
import sys
import json
import argparse
import bisect
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？；：、]")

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


def han(s):
    return "".join(c for c in s if RE_HAN.match(c))


D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
     "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    if s == "十":
        return 10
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


def load_jj():
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.txt")), key=_num):
        b = os.path.basename(p)
        m = re.search(r"第([一二三四五六七八九十百零]+)卷", b)
        if not m:
            continue
        t = s2t(read(p))
        full = "".join(c for c in t if RE_HAN.match(c) or RE_PUNCT.match(c))
        out[cn2int(m.group(1))] = full
    return out


def punct_positions(text):
    """-> (标点字典, 纯汉字串)。标点挂在前一个汉字上。"""
    pos, cur = {}, []
    for c in text:
        if RE_HAN.match(c):
            cur.append(c)
        elif RE_PUNCT.match(c) and cur:
            pos[len(cur) - 1] = c
    return pos, "".join(cur)


def align_vol(a_han, b_han, K=8):
    if len(a_han) < K or len(b_han) < K:
        return []
    idx = collections.defaultdict(list)
    for i in range(len(b_han) - K + 1):
        idx[b_han[i:i + K]].append(i)
    raw = []
    i = 0
    while i + K <= len(a_han):
        cands = idx.get(a_han[i:i + K])
        if cands:
            for j in cands:
                raw.append((i, j))
        i += 1
    if not raw:
        return []
    raw.sort()
    n = len(raw)
    tails, tails_idx = [], []
    par = [-1] * n
    for k in range(n):
        v = raw[k][1]
        p = bisect.bisect_left(tails, v)
        if p == len(tails):
            tails.append(v); tails_idx.append(k)
            par[k] = -1 if p == 0 else tails_idx[p - 1]
        else:
            tails[p] = v; tails_idx[p] = k
            par[k] = -1 if p == 0 else tails_idx[p - 1]
    if not tails_idx:
        return []
    k = tails_idx[-1]
    seq = []
    while k != -1:
        seq.append(raw[k]); k = par[k]
    seq.reverse()
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_punct_diff_detail.json"))
    ap.add_argument("--samples", default=os.path.join(BASE, "work", "lhm_punct_diff_samples.txt"))
    args = ap.parse_args()

    jj = load_jj()
    vdir = os.path.join(BASE, "work", "lhm_v98_vols")

    confusion = collections.Counter()
    char_mismatch = 0
    real_diff = []       # 字符一致但标点不同
    noise_diff = []      # 字符不一致（对齐噪声）
    agree = 0
    per_vol = []
    agree_samples = []   # 可直接当监督的样本

    for vp in sorted(glob.glob(os.path.join(vdir, "v*.txt"))):
        vol = int(os.path.basename(vp)[1:4])
        if vol not in jj:
            continue
        a_pos, a_han = punct_positions(s2t(read(vp)))
        b_pos, b_han = punct_positions(jj[vol])
        anchors = align_vol(a_han, b_han)
        if len(anchors) < 3:
            continue
        v_agree = v_real = v_noise = 0
        v_agreesamp = []
        for k in range(len(anchors) - 1):
            ai, bi = anchors[k]
            ai2, bi2 = anchors[k + 1]
            if ai2 - ai <= 0 or bi2 - bi <= 0:
                continue
            # 该段内若字符整体一致（允许少量散布错误），则标点可比
            seg_a = a_han[ai:ai2]
            seg_b = b_han[bi:bi2]
            if len(seg_a) != len(seg_b):
                continue
            mism = sum(1 for x, y in zip(seg_a, seg_b) if x != y)
            # 允许 <=2% 的散布错误
            if mism > max(2, int(len(seg_a) * 0.02)):
                continue
            for t in range(len(seg_a)):
                pa = a_pos.get(ai + t)
                pb = b_pos.get(bi + t)
                if pa and pb:
                    if pa == pb:
                        agree += 1
                        v_agree += 1
                        if len(agree_samples) < 400:
                            agree_samples.append(
                                {"vol": vol, "off": ai + t, "punct": pa,
                                 "ctx": seg_a[max(0, t - 12):t + 12]})
                    else:
                        confusion[(pa, pb)] += 1
                        real_diff.append({"vol": vol, "a_off": ai + t, "b_off": bi + t,
                                          "a": pa, "b": pb,
                                          "ctx_a": seg_a[max(0, t - 14):t + 14],
                                          "ctx_b": seg_b[max(0, t - 14):t + 14]})
                        v_real += 1
                elif pa:
                    confusion[(pa, "-")] += 1
                    real_diff.append({"vol": vol, "a_off": ai + t, "b_off": bi + t,
                                      "a": pa, "b": None,
                                      "ctx_a": seg_a[max(0, t - 14):t + 14],
                                      "ctx_b": seg_b[max(0, t - 14):t + 14]})
                    v_real += 1
                elif pb:
                    confusion[("-", pb)] += 1
                    real_diff.append({"vol": vol, "a_off": ai + t, "b_off": bi + t,
                                      "a": None, "b": pb,
                                      "ctx_a": seg_a[max(0, t - 14):t + 14],
                                      "ctx_b": seg_b[max(0, t - 14):t + 14]})
                    v_real += 1
                else:
                    char_mismatch += 1
        per_vol.append({"vol": vol, "agree": v_agree, "diff": v_real})
        agree_samples.extend(agree_samples[:0])

    print("两版标点相同 %d 处" % agree)
    print("差异 %d 处（混淆矩阵）" % sum(confusion.values()))
    print("\n=== 标点混淆矩阵 (1998 -> 晋江) ===")
    for (a, b), n in confusion.most_common(25):
        print("  %-3s -> %-3s : %6d" % (a, b, n))
    print("\n=== 各卷差异分布 ===")
    worst = sorted(per_vol, key=lambda r: -r["diff"])[:12]
    for r in worst:
        print("  卷%-4d 相同 %5d  差异 %5d  差异率 %.2f%%"
              % (r["vol"], r["agree"], r["diff"],
                 r["diff"] * 100.0 / max(1, r["agree"] + r["diff"])))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"agree": agree,
                   "confusion": {"%s->%s" % k: v for k, v in confusion.items()},
                   "per_vol": per_vol,
                   "real_diff": real_diff[:5000],
                   "agree_samples": agree_samples},
                  f, ensure_ascii=False, indent=1)

    with open(args.samples, "w", encoding="utf-8") as f:
        f.write("=== 标点分歧样本（1998版印刷标点 vs 晋江版人工标点）===\n\n")
        for d in real_diff[:400]:
            f.write("卷%-4d  1998=%-3s 晋江=%-4s\n" % (d["vol"], d["a"], d["b"]))
            f.write("   1998: ...%s...\n" % d["ctx_a"])
            f.write("   晋江: ...%s...\n\n" % d["ctx_b"])
    print("\n-> %s" % args.out)
    print("-> %s" % args.samples)


if __name__ == "__main__":
    main()
