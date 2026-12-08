# -*- coding: utf-8 -*-
"""步骤 E-2b：纯文本候选生成器（**生产口径**，不依赖任何标注）。

与 lhm_grid_cands.py 的关系
--------------------------
lhm_grid_cands.py 是「带标注」路径：段落边界已知（步骤 A/D 标注集），
用于**验收**候选生成器的上限。
本模块是「生产」路径：输入只有一行纯汉字（+ 可选已知段落切分），
用于**训练判定头**与**推理**。

⚠️ 三条铁律（勿改）
--------------------
1. 本模块**不得**使用任何 verse/联 标注。真值仅用于最后算指标。
2. 候选语义 = **韵句末字的字符下标**（标点落点），
   不是起始偏移。口径与 p10 的 `labs[-1] = L2I[ch]` 对齐。
3. 相位由 run 内 verse 段起始偏移的**众数投票**得出。
   在纯文本里没有 verse 段边界 ⇒ 改用「行内所有 mod-7 位置中，
   哪一个相位与行长整除关系最自洽」来定相位（见 infer_phase_text）。

纯文本相位推断
--------------
生产场景下，一行韵文 = 4 韵句 = 28 字（2 联），行首即联首。
所以相位几乎恒为 0（实测 98.48%）。
但行首 marker（3/4 字套数）、缺字占位符会整体平移相位。
⇒ 用「行内各相位自洽度」投票：
   对每个相位 r ∈ {0..6}，算「该相位下，段长为 7 倍数的连续段数」，
   取最优。缺字占位符（□/--）占 1 格但不占汉字数，
   故用「汉字数 mod 7」会有漂移 —— 用「占位符修正后的格数」才对。
"""
import config_paths as _cfg
import os
import re
import sys

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import lhm_grid_cands as GC

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
# 缺字占位符：占 1 格，不贡献汉字。
# ⚠️ 必须区分两个「看起来一样」的横线（步骤 A 实测）：
#     ― (U+2015 HORIZONTAL BAR)     = **缺字占位符**（占格）
#         例：「阵黑烟人不见」缺首字
#     — (U+2014 EM DASH)             = **标点噪声**（不占格）
#         例：「—齐哭叫娇娇子」是破折号
#   步骤 A 的 gap 字符分布（239,769 韵句）：
#     □:105  --:2  ―:1  f/W/M/"/1/'/3/±/@ 各 1
PLACEHOLDER = set("□○●―")

# ⚠️ **占位符口径的已知缺口（已量化，影响 0.05%）**
# 步骤 A 在全书识别出 120 处「格位占位符」，其中：
#     □  105 处  ← 显式白方块，本模块能识别 ✓
#     --   2 处  ← 双连字符，本模块折叠为 □ ✓
#     ―    1 处  ← U+2015，本模块识别 ✓
#     f/W/M/"/1/'/9/3/'/±/@ 各 1 处  ← **OCR 噪声字母，本模块识别不了 ✗**
# 这些噪声字母**在纯文本里与正文无法区分**（如「夫入公相肠f断」中的 f
# 到底是缺字还是原文的 f？），只有对照底本才能定。
# ⇒ 影响量：120 处 / 239,769 韵句 = **0.05%**，可接受；
#   残留表现为「该行格数 % 7 != 0」⇒ 触发双相位兜底。

PUN = re.compile(
    r"[，。？！；：、…—「」『』《》〈〉“”‘’\"'()（）\[\]【】"
    r"\-—_~·・\.\,\;\:\?\! 　\t　]+")


def strip_punct(s):
    """去标点与空白，保留汉字与缺字占位符。

    ⚠️ `--`（双连字符）在步骤 A 里是**占 1 格**的缺字占位符
       （`tokenize` 里 `DOUBLE_HYPHEN` 合并为 1 格），
       故必须先把它折叠成单个占位符，再删其余标点。
    """
    s = re.sub(r"-{2,}", "□", s)          # 双连字符 → 占位符（占 1 格）
    out = []
    for ch in s:
        if HAN.match(ch) or ch in PLACEHOLDER:
            out.append(ch)
    return "".join(out)


def cells_of(s):
    """把一行切成格位序列：每个元素占 1 格。

    返回 (cells, n_han)：
      cells = 逐格字符（缺字占位符也占一格）
      n_han = 汉字数
    """
    cells = []
    n_han = 0
    for ch in s:
        if HAN.match(ch):
            cells.append(ch)
            n_han += 1
        elif ch in PLACEHOLDER:
            cells.append(ch)
    return cells, n_han


def infer_phase_text(cells, step=GC.STEP):
    """纯文本相位推断。

    思路：真正的韵文行，其「格数」是 7 的倍数（4 韵句 = 28 格）。
    行首 marker 会让相位平移，但**格数**仍是 7 的倍数。
    ⇒ 对每个相位 r，检验「从 r 开始的每一段是否都是 7 的倍数格」，
      取自洽度最高的 r。

    实现：直接检验候选的「段整齐度」——
      对相位 r，段边界在 r, r+7, r+14, ...
      若整行格数 n 满足 (n - r) % 7 == 0 ⇒ 该相位下末段也是整格。
    由于行首 marker 的字数（3/4）未知，
    用「(n - r) % 7 == 0」筛出的相位通常有多个（7 个中有 1 个精确命中 0）。
    ⇒ 更稳的判据是**众数投票**：真实韵文行的每个韵句都是 7 格，
      段起点 ≡ r (mod 7)；散文行则无此规律。
      但纯文本没有段边界 —— 所以用「在 r 切分下的段长分布方差最小」。

    返回 (phase, conf)
    """
    n = len(cells)
    if n <= 0:
        return 0, 0.0
    best = (0, -1.0)
    for r in range(GC.STEP):
        # 该相位下的段长序列
        segs = []
        pos = r
        while pos < n:
            end = min(pos + GC.STEP, n)
            segs.append(end - pos)
            pos = end
        if not segs:
            continue
        # 完整段占比（长度恰为 7 的段）
        full = sum(1 for L in segs if L == GC.STEP)
        ratio = full / len(segs)
        if ratio > best[1]:
            best = (r, ratio)
    return best[0], best[1]


def candidates_text(line, step=GC.STEP, min_verse_len=14, long_line=56):
    """纯文本候选生成：给一行原始文本，返回候选**格位**下标。

    ⚠️ 返回的是**格位下标**（缺字占位符占 1 格），
       与步骤 A/D 标注集的 n_slot 口径一致。
       若要落到 p10 的**纯汉字流**坐标，用 `to_han_index` 换算。

    ═══════════════════════════════════════════════════════════════
    相位策略（P4，probe_e2_drift_adaptive.py 实测）
    ═══════════════════════════════════════════════════════════════
    基线相位 = 0（实测 100% 命中，无标注即可确定）。

    但原书有讹误（串列/衍字/缺字），会让**行内后半段相位漂移**：
      全书 79/239,769 韵句（0.033%）非 7 格，影响 70/33,844 行（0.21%）

    四种方案的实测对比（晋江版全量）：
      ┌ 方案                      ┌ 召回     ┌ 每韵句候选 ┐
      │ P1 单相位                 │ 99.0854% │ 1.000      │
      │ P2 无条件双相位           │ 99.2076% │ 2.001      │
      │ P3 格数%7≠0 才双相位      │ 99.1358% │ 1.015      │
      │ **P4 格数%7≠0 或长行才双**│ **99.2076%**│ **1.464** │
      └────────────────────────────┴──────────┴────────────┘
      ⇒ 选 P4：用 46% 额外判定成本换 0.12% 召回；
        且**每行候选数中位仅 4**（典型行 = 4 韵句 = 2 联），判定头负担极小。

    ═══════════════════════════════════════════════════════════════
    ⚠️ 适用域判别：格数须为 7 的倍数（≥2 韵句）
       格律对散文无效（7 倍数仅 9.7%~13.0%），不可全局套用。
    ═══════════════════════════════════════════════════════════════
    """
    s = strip_punct(line)
    if not s:
        return [], {"phase": 0, "conf": 0.0, "n_cells": 0, "n_han": 0,
                    "skipped": "empty"}
    cells, n_han = cells_of(s)
    n = len(cells)

    # --- 适用域判别 ---
    # ⚠️ 格数 % 7 != 0 的行**仍要启用候选**（P3 探针）：
    #    那 184 行（0.54%）恰是失准最严重的行 ——
    #    整行网格对不上，说明行内有漂移，正是候选最该覆盖的地方。
    #    它们用「双相位」兜底。
    #    真正的散文行靠「格数远小于 14」排除。
    if n < min_verse_len:
        return [], {"phase": 0, "conf": 0.0, "n_cells": n, "n_han": n_han,
                    "skipped": "too_short(%d cells)" % n}

    phase, conf = infer_phase_text(cells, step)
    r = (phase - 1) % step
    cands = {i for i in range(r, n, step) if 0 <= i < n}

    # --- 漂移自适应：格数非 7 倍数 或 长行 ⇒ 加第二相位 ---
    drifted = False
    if n % step != 0 or n > long_line:
        drifted = True
        r2 = (phase) % step            # 相位 +1
        cands |= {i for i in range(r2, n, step) if 0 <= i < n}

    return sorted(cands), {"phase": phase, "conf": conf, "n_cells": n,
                           "n_han": n_han, "drift": drifted, "skipped": ""}


def to_han_index(cells, cell_idx):
    """格位下标 → 纯汉字流下标。

    ⚠️ 若该格位本身是占位符（缺字），则它在纯汉字流里**不存在**，
       此时返回该格位**之前**的汉字数（即指向下一个汉字）。
       调用方须自行判断该候选是否落在汉字上。
    """
    n_han = 0
    for i in range(min(cell_idx + 1, len(cells))):
        if HAN.match(cells[i]):
            n_han += 1
    return n_han - 1 if n_han else -1
