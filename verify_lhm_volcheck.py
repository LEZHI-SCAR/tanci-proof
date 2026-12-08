# -*- coding: utf-8 -*-
"""卷级校验器：用 1998 侧的「第X卷」卷标韵句序列，
独立校验行级对齐的**绝对位置**是否正确。

原理
----
1998 版每卷开头有若干条「第X卷」卷标韵句（每卷约 9 条，连续重复），
共 360 卷 × 约 9 条 = 3,266 条。它们在正文韵句流中形成 **360 个卷边界**。

已知：
  卷1 首标 @ V2288，卷2 首标 @ V3767，卷3 @ V4528，卷4 @ V4865，…
  卷360 尾标 @ V684683

若行级对齐正确，则「卷 k 的首标韵句」应当被某个誊印行认领，
且各卷首标对应的**誊印行号**应单调递增，且相邻卷的行号差 ≈ 1,900 行。

本脚本：
  1. 抽 1998 侧每卷首标韵句号；
  2. 用 line_map9 的 v2row 反查「哪一行认领了它」；
  3. 与「卷首标 → 该卷第一行」的期望比较，输出逐卷偏差。

输出 logs/lhm_volcheck.json + 控制台摘要
"""
import os
import config_paths as _cfg
import os, re, sys, json, argparse

sys.stdout.reconfigure(encoding="utf-8")
BASE = _cfg.BASE
sys.path.insert(0, BASE)

import numpy as np
from lhm_align_line import load_v98_verses

RE_V98_VOL = re.compile(
    r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
    r"壹贰叁肆伍陆柒捌玖拾佰仟]+卷$")

CN_DIG = {c: i for i, c in enumerate("零一二三四五六七八九")}
CN_UNIT = {"十": 10, "百": 100, "千": 1000, "萬": 10000, "万": 10000}


def cn2num(s):
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if all("０" <= c <= "９" for c in s):
        return int(s.translate(str.maketrans("０１２３４５６７８９", "0123456789")))
    alt = {"壹": 1, "贰": 2, "叁": 3, "肆": 4, "伍": 5, "陆": 6, "柒": 7,
           "捌": 8, "玖": 9, "拾": 10, "佰": 100, "仟": 1000,
           "廿": 20, "卅": 30, "兩": 2, "两": 2, "○": 0, "〇": 0}
    if all(c in alt for c in s):
        return alt[s] if len(s) == 1 else None
    if "廿" in s:
        a, _, b = s.partition("廿")
        if a:
            return None
        if not b:
            return 20
        if len(b) == 1 and b in CN_DIG:
            return 20 + CN_DIG[b]
        return None
    if "卅" in s:
        a, _, b = s.partition("卅")
        if a:
            return None
        if not b:
            return 30
        if len(b) == 1 and b in CN_DIG:
            return 30 + CN_DIG[b]
        return None
    total = 0
    cur = 0
    seen = False
    for ch in s:
        if ch in CN_DIG:
            cur = CN_DIG[ch]
            seen = True
        elif ch in CN_UNIT:
            u = CN_UNIT[ch]
            if u >= 10000:
                total = (total + cur) * u
            else:
                total += (cur if cur else 1) * u
            cur = 0
            seen = True
        else:
            return None
    if not seen:
        return None
    return total + cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", default=os.path.join(BASE, "work", "lhm_align_page", "line_map9.npz"))
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "lhm_volcheck.json"))
    ap.add_argument("--tol", type=int, default=1500, help="卷首行偏差容忍（行）")
    a = ap.parse_args()

    verses = load_v98_verses(verbose=True)
    n_v = len(verses)

    # ---- 抽每卷首标 ----
    vol_first = {}
    vol_all = {}
    for j, v in enumerate(verses):
        t = v[1].strip()
        if not RE_V98_VOL.match(t):
            continue
        n = cn2num(t[1:-1])
        if n is None:
            continue
        vol_all.setdefault(n, []).append(j)
        if n not in vol_first:
            vol_first[n] = j
    vols = sorted(vol_first)
    print("1998 卷数 %d，卷标韵句 %d 条" % (len(vols), sum(len(v) for v in vol_all.values())),
          flush=True)

    # ---- 载入对齐表 ----
    z = np.load(a.align, allow_pickle=True)
    v2row = z["v2row"]
    row2v = z["row2v"]
    rowmeta = z["rowmeta"]
    print("对齐表 %s：命中行 %d / %d" % (os.path.basename(a.align),
                                        int((row2v >= 0).sum()), len(row2v)), flush=True)

    # ---- 逐卷：首标韵句被哪一行认领 ----
    recs = []
    prev_row = -1
    bad = 0
    for n in vols:
        j = vol_first[n]
        r = int(v2row[j]) if j < len(v2row) else -1
        # 该卷首标之后的下一个**非卷标**韵句，更能代表卷首正文
        j2 = -1
        for k in range(j + 1, min(j + 60, n_v)):
            if not RE_V98_VOL.match(verses[k][1].strip()):
                j2 = k
                break
        r2 = int(v2row[j2]) if j2 >= 0 else -1
        mono = (r >= 0 and r >= prev_row)
        if r >= 0:
            prev_row = r
        if not mono or r < 0:
            bad += 1
        recs.append({"vol": n, "v_first": j, "row_first": r,
                     "v_body": j2, "row_body": r2, "mono": bool(mono)})

    ok = [x for x in recs if x["row_first"] >= 0]
    print("\n卷首标被认领：%d / %d 册（%.1f%%），单调违例 %d"
          % (len(ok), len(recs), 100.0 * len(ok) / len(recs), bad), flush=True)

    # 相邻卷首行号差
    gaps = []
    for i in range(1, len(ok)):
        gaps.append(ok[i]["row_first"] - ok[i - 1]["row_first"])
    if gaps:
        g = np.array(gaps, dtype=float)
        print("相邻卷首行号差：中位 %.0f，均值 %.0f，std %.0f" %
              (np.median(g), g.mean(), g.std()), flush=True)

    # 用「首标行号 → 卷号」做线性回归，看残差
    if len(ok) > 10:
        xs = np.array([x["row_first"] for x in ok], dtype=float)
        ys = np.array([x["vol"] for x in ok], dtype=float)
        A = np.vstack([xs, np.ones(len(xs))]).T
        k, b = np.linalg.lstsq(A, ys, rcond=None)[0]
        resid = np.abs(A @ np.array([k, b]) - ys)
        print("卷首行号 ≈ %.2f × 卷号 + %.1f，残差中位 %.2f 卷，最大 %.2f 卷"
              % (k, b, np.median(resid), resid.max()), flush=True)
        print("  → 每卷 %.0f 行" % (1.0 / k if k else 0), flush=True)

    json.dump({"per_vol": recs,
               "claimed": len(ok), "total": len(recs),
               "mono_violations": bad},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
