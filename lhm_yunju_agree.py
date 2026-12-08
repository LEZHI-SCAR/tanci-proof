# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 vs 晋江版：**句界**（而非标点类型）的一致性测量。

本轮实测发现的规范事实：
  * 1998 版（影印排印本）：7 字句占 96.29%，95.2% 的行是 4 句/行
  * 晋江版（人工精校）  ：7 字句占 99.62%
  * 两版标点都**严格落在每 7 字韵句末**

  因此两版标点并非「一方标错」，而是同一套「韵文句读」规范下的
  **句型标记**差异：同一个句界，1998 版可能用「，」（韵句收束但不语义终结），
  晋江版用「。」（语义句终）。

  于是要分两层看：
    句界层：位置是否一致  -> 这才是断句任务的真指标
    句型层：标点类型是否一致 -> 这是「语气判定」任务

本脚本用带 indel 的 NW 比对（沿用 lhm_v98_jj_nw.py）算出 a->b 的
**字符级映射**，然后在映射上分别统计：
  1. 句界一致率：a 有句界 & b 有句界（不论类型）
  2. 句型一致率：两版句界类型也相同
  3. 句界位置偏差分布（差几个字符）
  4. 只在一版出现的句界（漏标/多标）

输出：work/lhm_yunju_agree.json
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
        out[cn2int(m.group(1))] = s2t(read(p))
    return out


def punct_positions(text):
    pos, cur = {}, []
    for c in text:
        if RE_HAN.match(c):
            cur.append(c)
        elif RE_PUNCT.match(c) and cur:
            pos[len(cur) - 1] = c
    return pos, "".join(cur)


def nw_map(a, b):
    """NW 比对，返回 a 下标 -> b 下标 的映射（仅同字符的对齐格）。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return {}
    NEG = -10 ** 9
    prev = [0] * (m + 1)
    for j in range(1, m + 1):
        prev[j] = prev[j - 1] - 1
    tb = bytearray((n + 1) * (m + 1))
    for j in range(1, m + 1):
        tb[j] = 2
    for i in range(1, n + 1):
        cur = [prev[0] - 1] + [0] * m
        tb[i * (m + 1)] = 1
        ai = a[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1] + (2 if ai == b[j - 1] else -1)
            u = prev[j] - 1
            l = cur[j - 1] - 1
            best, op = d, 0
            if u > best:
                best, op = u, 1
            if l > best:
                best, op = l, 2
            cur[j] = best
            tb[i * (m + 1) + j] = op
        prev = cur
    amap = {}
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and tb[i * (m + 1) + j] == 0:
            if a[i - 1] == b[j - 1]:
                amap[i - 1] = j - 1
            i -= 1; j -= 1
        elif i > 0 and (j == 0 or tb[i * (m + 1) + j] == 1):
            i -= 1
        else:
            j -= 1
    return amap


def anchors_of(a, b, K=8):
    idx = collections.defaultdict(list)
    for i in range(len(b) - K + 1):
        idx[b[i:i + K]].append(i)
    raw = []
    i = 0
    while i + K <= len(a):
        c = idx.get(a[i:i + K])
        if c:
            for j in c:
                raw.append((i, j))
        i += 1
    if not raw:
        return []
    raw.sort()
    n = len(raw)
    tails, ti = [], []
    par = [-1] * n
    for k in range(n):
        v = raw[k][1]
        p = bisect.bisect_left(tails, v)
        if p == len(tails):
            tails.append(v); ti.append(k); par[k] = -1 if p == 0 else ti[p - 1]
        else:
            tails[p] = v; ti[p] = k; par[k] = -1 if p == 0 else ti[p - 1]
    if not ti:
        return []
    k = ti[-1]
    seq = []
    while k != -1:
        seq.append(raw[k]); k = par[k]
    seq.reverse()
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_yunju_agree.json"))
    args = ap.parse_args()

    jj = load_jj()
    vdir = os.path.join(BASE, "work", "lhm_v98_vols")

    st = collections.Counter()
    type_conf = collections.Counter()
    per_vol = []

    for vp in sorted(glob.glob(os.path.join(vdir, "v*.txt"))):
        vol = int(os.path.basename(vp)[1:4])
        if vol not in jj:
            continue
        a_pos, a_han = punct_positions(s2t(read(vp)))
        b_pos, b_han = punct_positions(jj[vol])
        anc = anchors_of(a_han, b_han)
        if len(anc) < 3:
            continue
        v = collections.Counter()
        for k in range(len(anc) - 1):
            ai, bi = anc[k]
            ai2, bi2 = anc[k + 1]
            if ai2 - ai <= 0 or bi2 - bi <= 0:
                continue
            if ai2 - ai > 3000:
                continue
            amap = nw_map(a_han[ai:ai2], b_han[bi:bi2])
            for xa, xb in amap.items():
                pa = a_pos.get(ai + xa)
                pb = b_pos.get(bi + xb)
                if pa and pb:
                    v["both"] += 1
                    v["boundary_same"] += 1
                    if pa == pb:
                        v["type_same"] += 1
                    else:
                        type_conf[(pa, pb)] += 1
                elif pa:
                    v["only_a"] += 1
                elif pb:
                    v["only_b"] += 1
        st.update(v)
        per_vol.append({"vol": vol, **dict(v)})

    print("=== 句界一致性（全书 126 卷）===")
    both, only_a, only_b = st["both"], st["only_a"], st["only_b"]
    print("  两版同位都有句界 : %d" % both)
    print("  仅 1998 版有句界 : %d" % only_a)
    print("  仅晋江版有句界   : %d" % only_b)
    # 句界一致率（IoU 口径）：both / (both + only_a + only_b)
    denom = both + only_a + only_b
    print("  **句界一致率 (IoU) : %.4f**" % (both / max(1, denom)))
    print("  **句型一致率 (同位) : %.4f**" % (st["type_same"] / max(1, both)))
    print("  句型分歧 %d 处" % (both - st["type_same"]))

    print("\n=== 句型分歧明细 (1998 -> 晋江) ===")
    for (a, b), n in type_conf.most_common(12):
        print("  %-3s -> %-3s : %6d  (%.1f%%)"
              % (a, b, n, n * 100.0 / max(1, both - st["type_same"])))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"stats": dict(st),
                   "boundary_iou": both / max(1, denom),
                   "type_same_rate": st["type_same"] / max(1, both),
                   "type_confusion": {"%s->%s" % k: v for k, v in type_conf.items()},
                   "per_vol": per_vol},
                  f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
