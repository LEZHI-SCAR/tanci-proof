# -*- coding: utf-8 -*-
"""誊印侧卷标 ↔ 1998 侧卷标的**成对抽取**，用于校验对齐的绝对位置。

发现（上一轮诊断）：
  誊印侧「第贰拾玖卷」 ↔ 1998 侧「第二八卷」
  誊印侧「第叁拾叁卷」 ↔ 1998 侧「第三二卷」
  → 两套卷号**恒定差 1**（誊印从 1 起编，1998 从 0 起编）

用途：为对齐结果提供一条**独立于相似度**的绝对位置校验。
若某册的实际对齐位置与卷号推算位置系统性偏离，说明该册对齐漂移。

本脚本只做「成对抽取 + 差值分析」，不修改任何对齐产物。
"""
import os, re, sys, json, collections

sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

from lhm_align_line import load_v98_verses
from lhm_align_dp import load_rows
from lhm_align_dp9 import RE_MARK_ROW, RE_VOLMARK

# ---- 汉字数字 -> 阿拉伯数字 ----
CN_DIG = {c: i for i, c in enumerate("零一二三四五六七八九")}
CN_UNIT = {"十": 10, "百": 100, "千": 1000, "萬": 10000, "万": 10000}


def cn2num(s):
    """支持 '廿五' / '三十' / '一百零八' / '肆拾叁' 等。失败返回 None。"""
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    # 全角数字
    if all("０" <= c <= "９" for c in s):
        return int(s.translate(str.maketrans("０１２３４５６７８９", "0123456789")))
    # 异体数字
    alt = {"壹": 1, "贰": 2, "叁": 3, "肆": 4, "伍": 5, "陆": 6, "柒": 7,
           "捌": 8, "玖": 9, "拾": 10, "佰": 100, "仟": 1000,
           "廿": 20, "卅": 30, "兩": 2, "两": 2, "○": 0, "〇": 0}
    if all(c in alt for c in s):
        return alt[s] if len(s) == 1 else None
    # 常见组合式
    if "廿" in s:
        a, _, b = s.partition("廿")
        if a and any(c in CN_DIG for c in a):
            return None
        rest = b
        if rest and all(c in CN_DIG for c in rest) and len(rest) == 1:
            return 20 + CN_DIG[rest]
        if not rest:
            return 20
        return None
    if "卅" in s:
        a, _, b = s.partition("卅")
        if not a and (not b or (len(b) == 1 and b in CN_DIG)):
            return 30 + (CN_DIG[b] if b else 0)
        return None
    # 标准读法：十百千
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


RE_TENG_VOL = re.compile(r"^第([0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
                          r"壹贰叁肆伍陆柒捌玖拾佰仟]+)[卷巻]?$")
RE_V98_VOL = re.compile(r"^第([0-9０-９零〇○一二三四五六七八九十百千万萬廿卅"
                        r"壹贰叁肆伍陆柒捌玖拾佰仟]+)卷$")


def extract_teng(rows):
    """抽取誊印侧的行号 -> 卷号（仅册首标记行）。"""
    byf = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        byf.setdefault(pi, []).append(i)
    out = []   # (row, volnum)
    for pi, ris in byf.items():
        for i in ris[:6]:
            t = rows[i][0].strip()
            m = RE_TENG_VOL.match(t)
            if not m:
                continue
            n = cn2num(m.group(1))
            if n is None:
                continue
            # 只接受「卷」结尾的（册标不算卷号）
            if not re.search(r"[卷巻]$", t):
                continue
            out.append((i, n, t))
            break
    return out


def extract_v98(verses):
    """抽取 1998 侧的韵句下标 -> 卷号。"""
    out = []
    for j, v in enumerate(verses):
        t = v[1].strip()
        m = RE_V98_VOL.match(t)
        if not m:
            continue
        n = cn2num(m.group(1))
        if n is None:
            continue
        out.append((j, n, t))
    return out


def main():
    print("加载 1998 韵句 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    v98 = extract_v98(verses)
    print("  1998 卷标 %d 条" % len(v98), flush=True)

    base = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"),
                          encoding="utf-8"))
    rows = load_rows(base["pages"])
    teng = extract_teng(rows)
    print("  誊印卷标 %d 条（册首行）" % len(teng), flush=True)

    # ---- 差值分析：找恒定偏移 ----
    # 誊印侧按行号递增 → 卷号递增；1998 侧同理
    tv = [n for _, n, _ in teng]
    vv = [n for _, n, _ in v98]
    print("\n誊印卷号样本：", tv[:12], "...")
    print("1998 卷号样本：", vv[:12], "...")

    # 用「卷号首次出现位置」对齐
    t_first = {}
    for (r, n, t) in teng:
        t_first.setdefault(n, (r, t))
    v_first = {}
    for (j, n, t) in v98:
        v_first.setdefault(n, (j, t))

    common = sorted(set(t_first) & set(v_first))
    print("\n共有卷号 %d 个（前 20 个）" % len(common))
    for n in common[:20]:
        r, tt = t_first[n]
        j, vt = v_first[n]
        print("  卷%-4d 誊印行%-8d %-12s | 1998句%-8d %-12s"
              % (n, r, tt, j, vt))

    # 卷号序列位置关系
    print("\n卷号 → 韵句下标 的映射斜率（1998 侧）：")
    xs = [v_first[n][0] for n in common if n in v_first]
    ys = [n for n in common if n in v_first]
    if len(xs) > 2:
        import numpy as np
        A = np.vstack([xs, np.ones(len(xs))]).T
        k, b = np.linalg.lstsq(A, np.array(ys, dtype=float), rcond=None)[0]
        pred = A @ np.array([k, b])
        resid = np.abs(pred - np.array(ys, dtype=float))
        print("  线性拟合 韵句下标 ≈ %.1f × 卷号 + %.1f，残差中位 %.0f 最大 %.0f"
              % (k, b, float(np.median(resid)), float(resid.max())))
        print("  → 每卷约 %.0f 韵句" % k if k else "")

    json.dump({"teng": [(r, n, t) for r, n, t in teng],
               "v98": [(j, n, t) for j, n, t in v98]},
              open(os.path.join(BASE, "work", "lhm_align_page", "volmark_pairs.json"),
                   "w", encoding="utf-8"), ensure_ascii=False)
    print("\n-> work/lhm_align_page/volmark_pairs.json")


if __name__ == "__main__":
    main()
