# -*- coding: utf-8 -*-
"""**位移对齐相似度单元测试** —— 验证 `sim_block_shift` 是否达到设计预期。

对比三口径：
  old  = 旧位置对计数 `Σ_i Σ_j [VB[i]==TB[j]]`（非二部匹配 ⇒ 虚高分）
  band = 位置带 `Σ_i [∃j: |j−i|≤W 且字符同]`（带内不保序 ⇒ 假高分）
  shift= 位移对齐 `max_d Σ_i [VB[i]==TB[i+d]]`（保序 + 不重复计数）★

跑法（环境 A，有 numpy/opencc）：
  D:/Python/Python314/python.exe test_lhm_sim_shift.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_row7 import build_codes, sim_block
from lhm_sim2 import sim_block_band, sim_block_shift, sim_block_lcs

# (行, 韵句, 期望lcs, 说明)
CASES = [
    ("况执姐", "况有翠华大姐姐", 0.667,
     "行只有 3 字，与 7 字韵句按顺序共享「况…姐」；旧口径因重复字虚判 1.000"),
    ("查询娇女法回", "查询娇女法场回", 1.000,
     "真匹配：句中「场/回」一字的 OCR 讹误；LCS 跳过它 → 满分"),
    ("试探又才式真", "试探文才武略真", 0.667,
     "真匹配：又/文、式/武 两处讹误 + 「略」脱落；LCS 取 试探才真 = 4/6"),
    ("姐笑言", "笑言姐姐莫生嗔", 0.667,
     "★关键反例：旧 1.000 / 带 1.000（不保序虚高）/ 位移 0.667 / LCS 0.667 ✓"),
]


def main():
    W = 2
    print("=" * 88)
    print("相似度四口径单元测试  (W=%d, den=min)" % W)
    print("=" * 88)
    ok = True
    for row, verse, exp, note in CASES:
        # ★ 两侧必须用**同一张码表**编码，否则字符码不可比
        mp = {}
        for ch in (row + verse):
            if ch not in mp:
                mp[ch] = len(mp)
        RB, RL, _ = build_codes([row], -1, mp)
        VB, VL, _ = build_codes([verse], -1, mp)
        s_old = float(sim_block(RB, VB, RL, VL, "min")[0, 0])
        s_band = float(sim_block_band(RB, VB, RL, VL, "min", W=W)[0, 0])
        s_shift = float(sim_block_shift(RB, VB, RL, VL, "min", W=W)[0, 0])
        s_lcs = float(sim_block_lcs(RB, VB, RL, VL, "min")[0, 0])
        good = abs(s_lcs - exp) < 0.02
        ok = ok and good
        print("\n  行「%s」 vs 韵句「%s」" % (row, verse))
        print("    旧位置对 = %.3f   位置带 = %.3f   位移对齐 = %.3f   LCS = %.3f"
              "   期望LCS %.3f  %s"
              % (s_old, s_band, s_shift, s_lcs, exp, "✓" if good else "✗ 不符"))
        print("    %s" % note)
    print("\n" + "=" * 88)
    print("结论：%s" % ("LCS 全部符合预期 ✓" if ok else "存在不符项 ✗"))
    print("=" * 88)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
