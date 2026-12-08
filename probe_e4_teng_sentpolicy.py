# -*- coding: utf-8 -*-
"""步骤 E-4：誊印影印本**断句策略**的收益测算（纯离线，不跑模型）。

════════════════════════════════════════════════════════════════════
问题
════════════════════════════════════════════════════════════════════
手册 §8.1 记录：已交付的模型版成品
    7 字句仅 **31.4%**、1~3 字碎句 **191,908 个（25.8%）**、句长中位 6 / 均值 5.07
而晋江版真值：7 字句 99.5% / 句长 7 / 均值 7.00。

现状断句策略（build_lhm_teng2.py::stage_punct）：
  * 连续的 **7 字列**用 `is_verse_pair` 配成联 ⇒ 该联标「，」「。」；
  * **其它列一律让模型在列内自由断句**，只在列末强制收一次句。

问题就在第二条：誊印本 **一竖行 = 一个 7 字韵句位**（手册 §3.1 版式实证：
每页 8 竖栏 × 3 段，每竖行 = 一个 7 字七言韵句）。
⇒ 对 **≤7 格的列**，列内**不可能有句界**（格律上只有一个韵句）。
   让模型在列内自由断句 ⇒ 把一个韵句切碎 ⇒ **碎句的直接来源**。

════════════════════════════════════════════════════════════════════
本探针测算两种策略的句长分布（句长只取决于「切几刀」，与标点类型无关
⇒ **不需要跑模型**，纯离线即可）
════════════════════════════════════════════════════════════════════
  S0 现状：≤7 格列 → 模型在列内自由断句（用已交付成品的实测分布代替）
           ≥8 格列 → 同上
  S1 新策：≤7 格列 → **整列一句**（禁止列内断句）
           ≥8 格列 → 按 **7 格网格**切（串列 = 2~3 个韵句挤一行）

预期：S1 把碎句（1~3 字）压到只剩「本身就是 1~3 字的短列」（OCR 噪声），
      7 字句占比抬到 **OCR 完整率上限 41.62%**。
"""
import os
import re
import sys
import json
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
IDEAL = 7
PRODUCT = r"D:\文稿夹\新书\榴花梦-李桂玉\榴花梦-機械校對版.txt"


def load_cols():
    """正序底稿的列长序列（排除卷标记与版心）。"""
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base2.json"),
                       encoding="utf-8"))
    lens = []
    for pg in d["pages"]:
        us = pg.get("u") or []
        ks = pg.get("k") or []
        for i, t in enumerate(us):
            kind = ks[i] if i < len(ks) else "t"
            if kind != "t":
                continue
            s = t.strip()
            if not s or re.match(r"^=+\s*第", s):
                continue
            han = HAN.findall(s)
            if han:
                lens.append(len(han))
    return lens


def product_sent_lens():
    """已交付成品的句长分布（S0 现状的实测）。"""
    lens = []
    cur = 0
    with open(PRODUCT, encoding="utf-8") as f:
        for ln in f:
            for ch in ln:
                if HAN.match(ch):
                    cur += 1
                elif ch in "，。？！":
                    if cur:
                        lens.append(cur)
                        cur = 0
                elif ch in "\n\r　":
                    if cur:
                        lens.append(cur)
                        cur = 0
    if cur:
        lens.append(cur)
    return lens


def policy_S1(col_lens):
    """S1：≤7 格整列一句；≥8 格按 7 格网格切。"""
    out = []
    for L in col_lens:
        if L <= IDEAL:
            out.append(L)
        else:
            # 按 7 格网格切：7,7,...,余数；余数 < 7 时并入上一段？——
            # 不并入：串列本身就是「几个韵句挤一行」，切点应落在 7 的倍数上，
            # 末段短于 7 说明这一韵句缺字。
            seg = L // IDEAL
            rem = L % IDEAL
            for _ in range(seg):
                out.append(IDEAL)
            if rem:
                out.append(rem)
    return out


def policy_S1_merge(col_lens):
    """S1 变体：≥8 格按 7 格网格切，但**末段短于 4 格则并入上一段**。

    理由：末段 1~3 字更可能是「切错」而不是「缺字」
    （缺字在 7 格完整列上就已占 50.8%）。
    """
    out = []
    for L in col_lens:
        if L <= IDEAL:
            out.append(L)
        else:
            seg = L // IDEAL
            rem = L % IDEAL
            parts = [IDEAL] * seg
            if rem:
                if rem <= 3 and parts:
                    parts[-1] += rem
                else:
                    parts.append(rem)
            out.extend(parts)
    return out


def report(lens, label):
    c = Counter(lens)
    n = len(lens)
    if not n:
        return
    print("  %-26s 句数 %8d | 7字句 %6.2f%% | 1~3字碎句 %6.2f%% | 均句 %5.2f | 中位 %d"
          % (label, n, 100.0 * c[IDEAL] / n,
             100.0 * sum(c[i] for i in (1, 2, 3)) / n,
             sum(lens) / n, sorted(lens)[n // 2]))
    return {"n": n, "p7": c[IDEAL] / n, "frag": sum(c[i] for i in (1, 2, 3)) / n,
            "mean": sum(lens) / n}


def main():
    print("=" * 78)
    print("步骤 E-4：誊印影印本断句策略收益测算")
    print("=" * 78)

    cols = load_cols()
    print("\n底稿列数 %d" % len(cols))
    c = Counter(cols)
    print("  ≤7 格列 %d (%.2f%%)   8~14 格列 %d (%.2f%%)   >14 格列 %d (%.2f%%)"
          % (sum(v for k, v in c.items() if k <= 7),
             100.0 * sum(v for k, v in c.items() if k <= 7) / len(cols),
             sum(v for k, v in c.items() if 8 <= k <= 14),
             100.0 * sum(v for k, v in c.items() if 8 <= k <= 14) / len(cols),
             sum(v for k, v in c.items() if k > 14),
             100.0 * sum(v for k, v in c.items() if k > 14) / len(cols)))

    print("\n【句长分布对比】")
    try:
        s0 = product_sent_lens()
        report(s0, "S0 现状（已交付成品）")
    except Exception as e:
        print("  读成品失败: %s" % e)
        s0 = None

    s1 = policy_S1(cols)
    report(s1, "S1 列末收句 + 7格网格")

    s1m = policy_S1_merge(cols)
    report(s1m, "S1′ 末段<4字并入上一段")

    # ---- 分解：碎句从哪来 ----
    print("\n【碎句来源分解（S1 口径）】")
    short_cols = sum(v for k, v in c.items() if k <= 3)
    print("  本身就是 1~3 字的列（OCR 噪声/残行）：%d" % short_cols)
    print("  ⇒ 这是**碎句的地板**，断句算法无法消除（只能靠修 OCR）。")
    print("  S1 下 1~3 字句总来源：短列 %d + 长列末段 %d"
          % (short_cols,
             sum(1 for L in policy_S1(cols) if L <= 3) - short_cols))

    # ---- 与现状对比 ----
    if s0:
        c0 = Counter(s0)
        n0 = len(s0)
        f0 = sum(c0[i] for i in (1, 2, 3))
        f1 = sum(1 for L in s1 if L <= 3)
        print("\n【收益】")
        print("  碎句（1~3 字）：%d (%.2f%%)  →  %d (%.2f%%)   降幅 %.1f%%"
              % (f0, 100.0 * f0 / n0, f1, 100.0 * f1 / len(s1),
                 100.0 * (1 - f1 / max(1, len(s1)) / max(1e-9, f0 / n0))))
        print("  7 字句占比上限 = OCR 完整率 41.62%%（缺字列天然做不出 7 字句）")


if __name__ == "__main__":
    main()
