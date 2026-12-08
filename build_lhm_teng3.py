# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 → 机械校对版 v3：**列结构先验**（步骤 E 的生产落地）。

════════════════════════════════════════════════════════════════════
v2 为什么要改
════════════════════════════════════════════════════════════════════
v2（build_lhm_teng2.py）的断句策略：
  * 连续的 **7 字列**用 `is_verse_pair` 配成联 ⇒ 该联标「，」「。」；
  * **其它列一律让模型在列内自由断句**，只在列末强制收一次句。

第二条是碎句的直接来源。誊印本的版式（手册 §3.1，页 61 / 页 34 原图实证）：
    每页 **8 竖栏 × 3 段**，**每竖行 = 一个 7 字七言韵句**
⇒ 对 **≤7 格的列**，列内**不可能有句界**（格律上只有一个韵句位）。
   让模型在列内自由断句 = 把一个韵句切碎。

实测（probe_e4_teng_sentpolicy.py，纯离线测算句长分布）：
  ┌ 策略                                        ┌ 句数   ┌ 7字句 ┌ 碎句 ┐
  │ S0 现状（已交付成品）                       │ 743,260 │ 31.35% │ 25.82%│
  │ S1 列末收句 + 7 格网格切长列                │ 616,091 │ 47.77% │  3.81%│
  │ S1′ 同上 + 末段<4 字并入上一段             │ 607,053 │ 46.99% │  2.38%│
  └─────────────────────────────────────────────┴─────────┴────────┴──────┘
  ⇒ **碎句降幅 85.3%，且是零模型成本的纯规则改动。**

v3 的三条规则
-------------
  R1 **≤7 格的列 = 一个韵句位 ⇒ 整列一句，禁止列内断句**（92.45% 的列）
  R2 **>7 格的列 = 串列**（2~3 个韵句挤一行）⇒ 列内**按 7 格网格切**；
     末段短于 4 字时并入上一段（缺字多到 1~3 字的更可能是切错）
  R3 列末**必有标点**：类型取类型头在 4 类标点中的 argmax（不是 NONE）——
     「这一列是句末」是硬约束，「标什么」才交给模型。

★ **R1/R2 是边界规则（可靠）；R3 的标点类型交给模型（可靠）。
  但「联配对」已被实测否决 —— 默认 `--pair-mode none`。**

════════════════════════════════════════════════════════════════════
★★ 联配对为什么被否决（2026-10-30 深夜实测，重要）
════════════════════════════════════════════════════════════════════
v3 初版用「相邻两列 = 一联 ⇒ 上句「，」、下句「。」」来定标点类型。
端到端校验（`probe_e9_teng_punct_acc.py`，基准 = 1998 排印本**文件内真实标点**
且**排除行末韵句**，见该脚本的三个陷阱说明）：

  | 模式         | 整体一致率 | 联上句  | 联下句  | 模型先验 |
  |--------------|-----------|---------|---------|---------|
  | **none**     | **82.30%**| —       | —       | 81.11%  |
  | strict       | 72.48%    | 70.56%  | 29.96%  | 78.48%  |
  | lenient      | 见 §8.1′  | —       | —       | —       |

  ⇒ **联配对比模型先验还差 10 个百分点**；「联下句」只有 29.96%（比瞎猜还差）。

根因（逐列打印定位）：
  * 誊印本 **OCR 会把一个韵句切成两列**（实测 ci=1042「找柳小」底本无对应、
    v=−1）⇒ 「相邻两列 = 一联」的前提被打破 ⇒ 配对**相位从此永久漂移**，
    后面所有列的「上句/下句」全反（实测 ci=1038~1041 全对，ci=1043 起全反）。
  * 且联配对用的「联体例」与评测基准**同源**（`load_v98_verses` 对行末韵句
    也是按联体例补标点）⇒ 用它评测 = 循环论证。

⇒ **结论：边界靠版式先验（可靠），标点类型靠模型（可靠），联配对一律不用。**

⚠️ **7 字句占比的天花板 = OCR 完整率 41.62%**
   剩下 50.83% 的列是**缺字列**（6/5/4 格），它们天然做不出 7 字句
   ⇒ 那不是断句算法的问题，是**补字**的问题（另一条工作线）。
   而 47.77% > 41.62% 是因为串列切分也会切出 7 字段。

用法
----
    python build_lhm_teng3.py punct --limit 3            # 小规模试跑
    python build_lhm_teng3.py punct --out <新文件>        # 全书
    python build_lhm_teng3.py punct --audit <tsv>         # 额外出逐列审计表
⚠️ 默认**不覆盖**已交付的 `榴花梦-機械校對版.txt`，请显式指定 --out。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
TENG_DIR = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
# ★ 底稿版本定案：**base3**（按册号数字排序 ⇒ 行序 = 书序）。
#   base2 用的是 `sorted(glob.glob(...))` 文件名字符串序
#   （01…09, 100…109, 10, 110…）⇒ 全书行序错乱；
#   更致命的是**步骤 F 的对齐表就是按 base3 建的**：
#   `line_map12mr.npz` 的 rowmeta 与 load_rows(base3) 逐行 552,809/552,809 一致，
#   与 load_rows(base2) 只一致 28,471 行（5.2%）⇒ 用 base2 时底本对齐全废。
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
# 步骤 F 的对齐链产物（行 → 1998 韵句；串列切分段）
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
ALIGN_NPZ = os.path.join(ALIGN_DIR, "line_map12mr.npz")
SPLIT_NPZ = os.path.join(ALIGN_DIR, "split_map.npz")
# ★ 正文补字表（两段式，build_lhm_fill_table2.py 产出）⇒ **只取 Tier 1**
#   Tier 1（单缺字位，21,316 位）：A 级双向锚定 + 对位一致率**唯一最优**
#         ⇒ 位置是**推导**出来的；且与已交付《缺字補記》A 级几乎完全重合
#            （21,315 / 23,876）⇒ 正文与补记口径一致 ✓
#   Tier 2（多缺字位，25,658 行）：**整行复原**（补全后逐字等于底本该行）
#         ⇒ 等于把 1998 底本原文灌进誊印本，与「機械校對版 = 誊印影印本自身
#            可读化版本」的定位冲突，且全部落在《缺字補記》B 级
#            （補記A ∩ Tier2 = 0）⇒ **不进正文**，只在需要时用 --fill-npz 指定。
FILL_NPZ = os.path.join(BASE, "work", "lhm_fill_A2_T1.npz")
REPORT = os.path.join(BASE, "logs", "build_lhm_teng3_report.json")

PAGE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", re.M)
NL = re.compile(r"\r\n|\r|\n")
HAN = re.compile(r"[一-鿿]")
RE_JUAN = re.compile(r"^第[0-9一二三四五六七八九十百零兩两〇]+卷$")
RE_BANXIN = re.compile(r"榴花[夢梦]")
NO_TEXT = "无识别文字"
VERSE_LEN = 7
MIN_SEG = 4          # R2：末段短于 4 字则并入上一段


def classify_line(s):
    t = s.strip()
    if not t:
        return "skip", ""
    if NO_TEXT in t:
        return "skip", ""
    if re.fullmatch(r"[0-9〇○O\s]+", t):
        return "skip", ""
    if RE_JUAN.match(t):
        return "juan", t
    if RE_BANXIN.search(t) and len(t) <= 12:
        return "banxin", t
    if not HAN.search(s):
        return "skip", ""
    return "text", t


# ------------------------------------------------------------------ 阶段 2
def split_long_by_grid(n, step=VERSE_LEN):
    """R2：把 n 格的串列按 7 格网格切成若干段。

    返回段长 list：
      n=14 → [7, 7]        n=13 → [7, 6]
      n=20 → [7, 7, 6]     n=21 → [7, 7, 7]
    末段短于 MIN_SEG 时并入上一段（缺字多到 1~3 字更可能是切错）。
    """
    if n <= step:
        return [n]
    segs = [step] * (n // step)
    rem = n % step
    if rem:
        if rem < MIN_SEG and segs:
            segs[-1] += rem
        else:
            segs.append(rem)
    return segs


def grid_spans(n, step=VERSE_LEN):
    """把网格切的长度 list 转成**半开区间** [(s0, s1), ...]。

    ★ 区间约定必须与步骤 F 的 `split_map.npz` 一致：
      `spl_off` 存的是 **[start, end)** 半开区间**
      （实测：nchar=13 时 [(0,7),(7,13)] 恰好覆盖 13 格）。
      早期把 off 当闭区间读，会误判「切分不覆盖整列」。
    """
    out = []
    p = 0
    for L in split_long_by_grid(n, step):
        out.append((p, p + L))
        p += L
    return out


def sv_spans(sv, L):
    """把步骤 F 的实际切分 `sv` 转成半开区间段；不覆盖整列时返回 None。

    ★ 何时可用（实测 `probe_e16_split_boundary.py`，全书 563,186 列）：
      * 有 `sv` 的串列里 **92.4%** 的 off **完整覆盖整列**（首尾相接、末端 = 列长）；
      * 这部分列的**底本标点覆盖率从 9.2% 提升到 98.7%**；
      * 且 sv 的切点**比 7 格网格更合理**（它按内容反推，考虑了缺字）：
        例 `L=16`：sv 切 12+4 两段（= 2 个韵句），
        网格切 7+7+1 三段（把一个韵句劈成两半）。
    """
    if not sv or len(sv) < 2:
        return None
    if sv[0][0] != 0 or sv[-1][1] != L:
        return None
    for i in range(len(sv) - 1):
        if sv[i + 1][0] != sv[i][1]:
            return None
    return [(int(s), int(e)) for (s, e, _v) in sv]


def pair_lenient(s1, s2, rules):
    """**放宽的联配对**（缺字列专用）。

    `rules.is_verse_pair` 要求两列**都恰好 7 字** ⇒ 在誊印本上只命中
    24% 的列（实测 3 册：1,284/5,331），因为 **50.83% 的列是缺字列**
    （6/5/4 格）⇒ 76% 的列的标点类型只能靠模型先验 ⇒ 类型分布必然偏。

    本判据放宽长度，但保留内容判据：
      * 两列都是**韵文位**（长度 ≤ 7 格）；
      * **末字不同**（《再生缘》实测相邻 7 字句末字相同率仅 0.1%）；
      * 韵部已知且相同 ⇒ 不配对。
    代价：缺字列的末字可能恰好是漏掉的那个（7 格缺 1 字时约 1/7 概率），
    此时末字判据失效 ⇒ 约 14% 的配对可能失效（偏保守，不会造出假联）。

    ⚠️ 风险：说白列若也短于 7 格，会被误配。是否采用**必须实测对比**。
    """
    if not (1 <= len(s1) <= VERSE_LEN and 1 <= len(s2) <= VERSE_LEN):
        return False
    a, b = s1[-1], s2[-1]
    if a == b:
        return False
    ra, rb = rules.rhyme_of(a), rules.rhyme_of(b)
    if ra and rb and ra == rb:
        return False
    return True


def load_bottom_punct(use_last=True):
    """载入「底本对齐直取标点」所需的全部索引。

    ★ 为什么走这条替代联配对：
      联配对假设「相邻两列 = 一联」，但 OCR 会把一个韵句切成两列
      （实测切错列 15.75%）⇒ 相位永久漂移 ⇒ 逐条准确率暴跌
      （none 82.30% > strict 72.48% > lenient 56.34%）。
      而**底本对齐**（步骤 F 已产出 `line_map12mr.npz`，覆盖 94.08% 的誊印行）
      能**直接给出该列对应韵句在 1998 排印本里的标点**，**不依赖任何列间假设**。

    返回 (rowidx, row2v, seg_verses, verse_punct, verse_punct_last)，任一文件缺失则返回 None。
      rowidx      : {(页下标, 页内行下标) -> 行号 ri}
      row2v       : 行号 ri -> 1998 韵句号（-1 = 未对齐）
      seg_verses  : {ri: [(段起, 段止, 韵句号), ...]}（串列切分段，按段起排序）
      verse_punct : {韵句号: 底本标点}（**仅**「文件内有真实标点」且「非行末」的）
      verse_punct_last : {韵句号: 底本标点}（**含行末**韵句的标点）
        ★ 为什么需要它：串列内部切点段（`grid`）与模型先验段（`model`）
          对应的韵句**全部是行末韵句**（实测：干净表查不到、含行末表查得到）
          ⇒ 旧版一律拿不到底本标点 ⇒ 内部切点固定落「，」，
          而底本里这些韵句 **89.4% 是「。」** ⇒ 全书 `grid` 段一致率仅 **1.15%**。
        ★ 行末标点**可信度已独立验证**：同文本在行末/非行末交叉验证
          **93.93% 一致**（3,018/3,213，`probe_e14_last_punct.py`）
          ⇒ 行末标点不是「排版垃圾」，而是**联下句语义**的真实体现。
    """
    if not (os.path.exists(ALIGN_NPZ) and os.path.exists(SPLIT_NPZ)):
        print("  [底本标点] 对齐表缺失 ⇒ 关闭该模式", flush=True)
        return None
    from lhm_v98_marked import load_v98_verses_marked
    z = np.load(ALIGN_NPZ)
    row2v = z["row2v"]
    rowmeta = z["rowmeta"]
    rowidx = {}
    for ri in range(len(rowmeta)):
        rowidx[(int(rowmeta[ri][0]), int(rowmeta[ri][1]))] = ri

    sz = np.load(SPLIT_NPZ)
    seg_verses = collections.defaultdict(list)
    for k in range(len(sz["spl_ri"])):
        ri = int(sz["spl_ri"][k])
        seg_verses[ri].append((int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
                                int(sz["spl_v"][k])))
    for ri in seg_verses:
        seg_verses[ri].sort()

    verse_punct = {}
    verse_punct_last = {}
    verses = load_v98_verses_marked()
    for vv, item in enumerate(verses):
        punct_file = item[2]
        if not punct_file:
            continue
        if item[3]:
            verse_punct_last[vv] = punct_file
        else:
            verse_punct[vv] = punct_file
    print("  [底本标点] 对齐行 %d，干净底本标点韵句 %d/%d，行末底本标点韵句 %d"
          % (len(rowidx), len(verse_punct), len(verses), len(verse_punct_last)),
          flush=True)
    return (rowidx, row2v, dict(seg_verses), verse_punct,
            verse_punct_last if use_last else {})


def load_fill_table(path=None):
    """载入 A 级补字表 ⇒ {(页下标, 行内下标): [(汉字序位置, 字, 底本位), ...]}。

    ★ 补字表按**行号 ri** 索引（与 `line_map12mr.npz` 的 rowmeta 同序），
      这里换算成 `(页下标, 行内下标)` 以便在 chars 流构造时直接命中。
    ★ 位置 = 该行**汉字序列**内的插入下标（不含标点）
      —— 因为生产端的列文本会先经 `HAN.findall()` 取汉字。
    ★ 字形 = `ch_t`：**字形投票**的结果（该字在 OCR 全书出现次数较多的那个形）。
      ⚠️ 不是「一律繁体」——《缺字補記》/《校記》一律繁体，但**正文必须跟随
      OCR 的实际字形**（誊印本 OCR 正文本身繁简高度混用，否则一行内繁简混用）。
      真·多对一（一个简体 → 多个繁体）实测全书仅 11 组且 0 命中。
    ★ 同一下标可能对应**多个**补字位（相邻缺位）⇒ 必须带**底本位**做次序仲裁。
    """
    p = path or FILL_NPZ
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    zr = np.load(ALIGN_NPZ, allow_pickle=True)
    rowmeta = zr["rowmeta"]
    ri = z["ri"]
    pos = z["pos"]
    ch_t = z["ch_t"]
    bj = z["bj"] if "bj" in z.files else np.zeros(len(ri), dtype=np.int32)
    out = collections.defaultdict(list)
    for k in range(len(ri)):
        r = int(ri[k])
        if r < 0 or r >= len(rowmeta):
            continue
        pi = int(rowmeta[r][0])
        li = int(rowmeta[r][1])
        out[(pi, li)].append((int(pos[k]), str(ch_t[k]), int(bj[k])))
    for key in out:
        out[key].sort()
    return dict(out)


def stage_punct(model_name, out, limit=0, bnd_thresh=None, density=None,
                pair_mode="strict", audit_path=None, bottom_punct="auto",
                bottom_punct_last=True, split_source="grid", fill_missing=False,
                grid_punct="model2"):
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    import tanci_rules
    from train_punct_bert import BertPunct, BERT_DIR

    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    if limit:
        pages = pages[:limit]
    print("底稿载入: %d 页" % len(pages))

    mdl = model_name
    if not os.path.isabs(mdl):
        mdl = os.path.join(BASE, "models", mdl)
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(mdl, map_location="cpu")
    if isinstance(sd, dict):
        for key in ("state", "model_state", "model"):
            if key in sd:
                sd = sd[key]
                break
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(int(os.environ.get("PUNCT_THREADS", "8")))
    print("标点模型: %s" % mdl)

    rules = tanci_rules.TanciRules()
    bot = None
    if bottom_punct and bottom_punct != "off":
        bot = load_bottom_punct(use_last=bottom_punct_last)
    # ---- 补字（A 级 · 两段式）----
    # ★ 为什么补字在**底本直取标点之前**注入：补了字，标点模型看到的上下文也变了
    #   ⇒ 断句与标点类型应基于补齐后的文本判断。
    # ★ 补字表口径（`build_lhm_fill_table2.py`）—— **两段式，每条补字都由数据推导**：
    #   Tier 1（单缺字位行）：该位是 **A 级**（左右各 ≥2 字连续精确匹配）
    #     且在「底本哪一位被丢」的**全假设空间**里，**对位一致率唯一最优**
    #     （或并列者产出逐字相同 ⇒ 无害平手）⇒ 位置是**推导**出来的。
    #     ⚠️ 判定「某字该放哪一格」必须用**对位一致率**，不能用 LCS
    #       （LCS 是子序列度量、允许跨位匹配 ⇒ 实测会造出 44.3% 的假平手）。
    #   Tier 2（多缺字位行）：**整行复原** —— 补全后整行**逐字等于底本该行**，
    #     且所有满足该条件的假设给出**同一个输出** ⇒ 位置与字形同时被认证。
    #   C 级（单向锚定）位置不可信 ⇒ 只进《缺字補記》，不改正文。
    fill_idx = None
    n_fill_chars = 0
    if fill_missing:
        fill_idx = load_fill_table()
        if fill_idx is None:
            print("  [补字] 补字表缺失 ⇒ 关闭补字", flush=True)
        else:
            print("  [补字] 两段式 A 级补字表：%d 行 / %d 字"
                  % (len(fill_idx), sum(len(v) for v in fill_idx.values())),
                  flush=True)
    t0 = time.time()
    out_lines = []
    n_punct = 0
    n_verse = 0
    n_sent = 0
    n_grid_split = 0
    n_col_whole = 0
    n_pair_total = 0
    n_bot_hit = 0
    n_bot_miss = 0
    audit = []
    cur_f = None

    by_file = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        by_file.setdefault(pg["f"], []).append((pi, pg))

    for fname, pgs in by_file.items():
        out_lines.append("")
        out_lines.append("【%s】" % fname.replace("_RapidOCRver_", "").replace(".txt", ""))
        cols = []
        for pi, pg in pgs:
            for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
                cols.append((t, k, pi, li))
        chars = []
        spans = []
        colmeta = []
        for t, k, pi, li in cols:
            st = len(chars)
            # ★ 补字（A 级）：在**进入 chars 流之前**注入 ⇒
            #   标点模型看到的也是补齐后的文本（否则补了字、模型仍按缺字上下文断句）。
            #   插入位置 = 该行**汉字序列**内的下标（补字表按汉字序列计，不含标点）。
            if fill_idx is not None and k in ("text", "t"):
                key = (pi, li)
                add = fill_idx.get(key)
                if add:
                    han = HAN.findall(t)
                    # 多个补字位：按**插入下标倒序**插入，避免位移；
                    # ★ 同一下标的多个补字位（相邻缺位）按**底本位倒序**插入，
                    #   这样最终落在该槽位内的字是**底本位升序**（与底本行序一致）。
                    for pos, ch, bj in sorted(add, key=lambda x: (-x[0], -x[2])):
                        if 0 <= pos <= len(han):
                            han.insert(pos, ch)
                            n_fill_chars += 1
                    t = "".join(han)
            chars.extend(HAN.findall(t))
            spans.append((st, len(chars) - 1, k))
            colmeta.append((pi, li))
        if not chars:
            continue
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, chars, max_len=256, stride=224, batch=24)
        th = bnd_thresh
        if th is None:
            th = punct_decide.calibrate_threshold(tp, bp, target_density=density)
        print("  %s: %d 字, 边界阈值 %.2f" % (fname[:20], len(chars), th), flush=True)
        pred = punct_decide.decide(tp, bp, bnd_thresh=th)

        # ---- 联配对 ----
        # strict : `rules.is_verse_pair`（要求两列都恰好 7 字）⇒ 誊印本只命中 24% 的列
        # lenient: 放宽到「≤7 格的韵文位」，保留末字/韵部内容判据
        # none   : **完全不配对**（每列的标点类型全交给模型）
        #   ★ 2026-10-30 深夜实测：`none` 的端到端准确率**高于** strict/lenient。
        #     原因：联配对假设「相邻两列 = 一联」，但 OCR 会把一个韵句**切成两列**
        #     （实测 ci=1042「找柳小」底本无对应 v=−1）⇒ 一旦出现这种列，
        #     配对的**相位就永久漂移**，后面所有列的「上句/下句」全反。
        #     而模型（p10）有整行上下文，不受相位影响 ⇒ 模型先验反而更准。
        pair_mode = pair_mode.lower()
        pair_open = set()
        pair_close = set()
        n_pair = 0
        if pair_mode == "none":
            pass
        elif pair_mode == "strict":
            is_seven = [(k in ("text", "t") and (en - st + 1) == VERSE_LEN)
                        for (st, en, k) in spans]
            i = 0
            n = len(spans)
            while i < n - 1:
                if is_seven[i] and is_seven[i + 1]:
                    s1 = "".join(chars[spans[i][0]:spans[i][1] + 1])
                    s2 = "".join(chars[spans[i + 1][0]:spans[i + 1][1] + 1])
                    if rules.is_verse_pair(s1, s2):
                        pair_open.add(i)
                        pair_close.add(i + 1)
                        n_pair += 1
                        i += 2
                        continue
                i += 1
        else:
            is_vslot = [(k in ("text", "t") and (en - st + 1) <= VERSE_LEN)
                        for (st, en, k) in spans]
            i = 0
            n = len(spans)
            while i < n - 1:
                if is_vslot[i] and is_vslot[i + 1]:
                    s1 = "".join(chars[spans[i][0]:spans[i][1] + 1])
                    s2 = "".join(chars[spans[i + 1][0]:spans[i + 1][1] + 1])
                    if pair_lenient(s1, s2, rules):
                        pair_open.add(i)
                        pair_close.add(i + 1)
                        n_pair += 1
                        i += 2
                        continue
                i += 1
        n_col_total = sum(1 for (st, en, k) in spans if k in ("text", "t"))
        n_pair_total += n_pair
        print("  联配对 %s：%d 对（覆盖 %.1f%% 的正文列）"
              % (pair_mode, n_pair, 100.0 * 2 * n_pair / max(1, n_col_total)),
              flush=True)

        # ---- 输出 ----
        for ci, (st, en, k) in enumerate(spans):
            if k in ("juan", "j"):
                out_lines.append("".join(chars[st:en + 1]))
                continue
            if k in ("banxin", "b"):
                out_lines.append("".join(chars[st:en + 1]))
                continue
            L = en - st + 1

            # === 该列 → 1998 韵句（经步骤 F 对齐表；不依赖任何列间假设）===
            # R1：整列一句 ⇒ 1 段；R2：串列 ⇒ 段边界优先用**步骤 F 的实际切点**
            #     （E-4h），没有才退回 7 格网格。
            segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
            vlist = None
            if bot is not None:
                ri = bot[0].get((colmeta[ci][0], colmeta[ci][1]))
                if ri is not None:
                    if len(segs) == 1:
                        v = int(bot[1][ri])
                        if v >= 0:
                            vlist = [v]
                    else:
                        sv = bot[2].get(ri)
                        # ★★ E-4h：**可选**用步骤 F 的实际切点做段边界。
                        #   ⚠️ **实测否证（2026-10-31，全书口径）**：
                        #   收益 = 底本直取覆盖 +0.37 点（87.85% → 88.22%）；
                        #   代价 = **7 字句占比 −2.44 点**（47.28% → 44.84%）、
                        #         **>7 字段 +0.66 点**（0.94% → 1.60%，
                        #         即「一段里塞了两个韵句」⇒ 断句实质错误）。
                        #   ⇒ **默认不用**（`--split-source grid`）；
                        #     保留 `sv` 开关仅供复现与后续研究。
                        if split_source == "sv":
                            sp = sv_spans(sv, L)
                            if sp is not None:
                                segs = sp
                                vlist = [v for (_, _, v) in sv]
                        elif sv and len(sv) == len(segs):
                            vlist = [v for (_, _, v) in sv]

            # === R1：≤7 格的列 = 一个韵句位 ⇒ 整列一句 ===
            if L <= VERSE_LEN:
                n_col_whole += 1
                pt = None
                role = None
                if vlist:
                    pu = bot[3].get(vlist[0])
                    if pu:
                        pt, role = pu, "bottom"
                        n_bot_hit += 1
                    else:
                        # ★ 行末底本标点（第二级来源）：
                        #   整列一句但韵句是「行末韵句」时，干净表查不到 ⇒
                        #   旧版只能回退模型（71.42%）；
                        #   行末标点经独立交叉验证 **93.93% 可信** ⇒ 优先用它。
                        pu = bot[4].get(vlist[0])
                        if pu:
                            pt, role = pu, "bottom_last"
                            n_bot_hit += 1
                if pt is None:
                    n_bot_miss += 1
                    if ci in pair_close:
                        pt = "。"
                        role = "close"
                    elif ci in pair_open:
                        pt = "，"
                        role = "open"
                    else:
                        # R3：列末必有标点；类型取 4 类 argmax（不给 NONE）
                        typ = int(tp[en][1:].argmax()) + 1
                        pt = punct_decide.LABELS[typ]
                        role = "model"
                out_lines.append("".join(chars[st:en + 1]) + pt)
                audit.append((fname, colmeta[ci][0], colmeta[ci][1], ci, L,
                              1, pt, role, "".join(chars[st:en + 1])))
                n_punct += 1
                n_sent += 1
                continue

            # === R2：>7 格的列 = 串列 ⇒ 段边界（步骤 F 实际切点，缺则 7 格网格）===
            n_grid_split += 1
            seg_pts = []
            seg_roles = []
            for si, (s0, s1) in enumerate(segs):
                p = st + s0
                q = st + s1 - 1
                pt = None
                role = None
                if vlist:
                    pu = bot[3].get(vlist[si])
                    if pu:
                        pt, role = pu, "bottom"
                        n_bot_hit += 1
                    else:
                        # ★ 行末底本标点（第二级来源）：
                        #   ★ 串列内部切点段的韵句**全是行末韵句**
                        #     （实测：干净表查不到、含行末表查得到）
                        #   ⇒ 旧版固定落「，」，而底本里这些韵句
                        #     **89.4% 是「。」** ⇒ 全书 grid 段一致率仅 **1.15%**。
                        #   ⇒ 改为抄行末底本标点（93.93% 可信）。
                        pu = bot[4].get(vlist[si])
                        if pu:
                            pt, role = pu, "bottom_last"
                            n_bot_hit += 1
                if pt is None:
                    n_bot_miss += 1
                    if si == len(segs) - 1:
                        # 末段：R3 类型取 4 类 argmax
                        typ = int(tp[q][1:].argmax()) + 1
                        pt = punct_decide.LABELS[typ]
                        role = "model"
                    else:
                        # 内部切点：连「行末标点」都取不到 ⇒ 兜底
                        # ★ E-48b 反事实评测（116,526 段样本）结论：
                        #   旧版固定落「，」，在 R2 内部切点上仅 **51.30%** 准确；
                        #   改用「模型 argmax 且**只在「，/。」两类里选**」达 **70.16%**
                        #   （+18.86 点），且在**边界相符**的列上达 91.44%（+39.3 点）。
                        #   验证集（按文件隔离的另 20 册）复现 +1.16 点（全书口径）。
                        #   ⇒ 内部切点不再固定「，」，改由模型定类型。
                        #   ⚠️ 只限「，/。」两类：内部切点不存在「？/！」语义
                        #     （E-48b：R3 限 2 类 70.16% ≥ R1 全 4 类 69.71%）。
                        if grid_punct == "model2":
                            typ2 = int(tp[q][1:3].argmax()) + 1
                            pt = punct_decide.LABELS[typ2]
                            role = "grid_model"
                        else:
                            pt = "，"
                            role = "grid"
                seg_pts.append(pt)
                seg_roles.append(role)
                out_lines.append("".join(chars[p:q + 1]) + pt)
                n_punct += 1
                n_sent += 1
            audit.append((fname, colmeta[ci][0], colmeta[ci][1], ci, L,
                          len(segs), "|".join(seg_pts), "|".join(seg_roles),
                          "".join(chars[st:en + 1])))

        if (time.time() - t0) % 60 < 5:
            print("    已用 %.0fs" % (time.time() - t0), flush=True)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("输出: %s" % out)
    print("  行数 %d，标点 %d，韵句 %d，句数 %d" %
          (len(out_lines), n_punct, n_verse, n_sent))
    print("  整列一句的列 %d   网格切分的串列 %d" % (n_col_whole, n_grid_split))
    if fill_missing:
        print("  ★ A 级补字：%d 字" % n_fill_chars)

    if audit_path:
        with open(audit_path, "w", encoding="utf-8") as f:
            f.write("file\tpage\tline\tcol\tnchar\tnseg\tpuncts\troles\ttext\n")
            for r in audit:
                f.write("%s\t%d\t%d\t%d\t%d\t%d\t%s\t%s\t%s\n" % r)
        print("审计表: %s（%d 列）" % (audit_path, len(audit)))

    # ---- 质检（口径同 v2 / lhm_v98_punct_spec.py）----
    import statistics
    lens = []
    punc_dist = collections.Counter()
    for l in out_lines:
        if not l or l.startswith("【"):
            continue
        for ch in l:
            if ch in "，。？！":
                punc_dist[ch] += 1
        b = re.sub(r"[，。？！]", "", l)
        if b:
            lens.append(len(HAN.findall(b)))
    if lens:
        c = collections.Counter(lens)
        n_pu = max(1, sum(punc_dist.values()))
        print("\n=== 质检 ===")
        print("  句数 %d  句长中位 %d 均值 %.2f" %
              (len(lens), statistics.median(lens), statistics.mean(lens)))
        print("  7 字句 %.2f%%  1~3 字碎句 %.2f%%" %
              (100.0 * c[VERSE_LEN] / len(lens),
               100.0 * sum(c[i] for i in (1, 2, 3)) / len(lens)))
        print("  句长分布(前12): %s" % dict(sorted(c.items())[:12]))
        print("  标点类型分布: %s" % {k: "%.2f%%" % (100.0 * v / n_pu)
                                      for k, v in punc_dist.most_common()})
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"pages": len(pages), "lines": len(out_lines),
                   "punct": n_punct, "verse": n_verse, "sent": n_sent,
                   "col_whole": n_col_whole, "grid_split": n_grid_split,
                   "pair_mode": pair_mode, "n_pair": n_pair_total,
                   "bottom_punct": {"hit": n_bot_hit, "miss": n_bot_miss},
                   "fill_missing": {"on": bool(fill_missing),
                                    "chars": n_fill_chars},
                   "punc_dist": dict(punc_dist),
                   "model": model_name}, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["punct"])
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--out", default=os.path.join(NEWBOOK, "榴花梦-李桂玉",
                                                  "榴花梦-機械校對版-v3.txt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bnd", type=float, default=None)
    ap.add_argument("--density", type=float, default=None)
    ap.add_argument("--pair-mode", choices=["strict", "lenient", "none"],
                    default="none",
                    help="联配对判据：strict=两列都须恰好 7 字（is_verse_pair）；"
                         "lenient=放宽到 ≤7 格的韵文位；"
                         "none=不配对（★默认：实测准确率最高 82.30%% vs strict 72.48%%）")
    ap.add_argument("--audit", default=None,
                    help="输出逐列标点审计表（TSV）：文件/页/行/列/字数/段数/标点/角色/文本")
    ap.add_argument("--bottom-punct", choices=["auto", "off"], default="auto",
                    help="底本对齐直取标点：auto=该列若能对齐到 1998 韵句、"
                         "且该韵句在印刷本里有真实标点且非行末 ⇒ 直接用底本标点；"
                         "off=只用模型（★auto 端到端准确率实测更高）")
    ap.add_argument("--split-source", choices=["grid", "sv"], default="grid",
                    help="★ 串列的段边界来源：grid=7 格网格（★默认，E-4h 实测否证了 sv）；"
                         "sv=步骤 F 的实际切点（实测：底本直取 +0.37 点，"
                         "但 7 字句占比 −2.44 点、>7 字段 +0.66 点 ⇒ 得不偿失）")
    ap.add_argument("--bottom-punct-last", choices=["on", "off"], default="on",
                    help="★ 允许使用**行末韵句**的底本标点（第二级来源）："
                         "串列内部切点段与模型先验段对应的韵句全是行末韵句，"
                         "旧版只能回退「，」/模型 ⇒ 全书 grid 段一致率仅 1.15%%；"
                         "行末标点经独立交叉验证 93.93%% 可信 ⇒ on=直接抄底本行末标点；"
                         "off=复现旧行为")
    ap.add_argument("--fill-missing", choices=["on", "off"], default="off",
                    help="★ A 级补字：把 OCR 漏掉的字按 1998 底本补回"
                         "（默认只用 Tier1：单缺字位、位置由对位一致率唯一推导，"
                         "与《缺字補記》A 级口径一致；"
                         "Tier2 整行复原不进正文，需显式 --fill-npz 指定）；"
                         "★ 默认 off（保持已交付成品不变）")
    ap.add_argument("--fill-npz", default=None,
                    help="★ 补字表路径（默认 work/lhm_fill_A2_T1.npz）；"
                         "指定 work/lhm_fill_A.npz = v1 口径（A 级 1 位）；"
                         "指定 work/lhm_fill_A2.npz = 含 Tier2 整行复原（不推荐）")
    ap.add_argument("--grid-punct", choices=["model2", "fixed"], default="model2",
                    help="★ R2 串列内部切点的兜底方式（E-48b 反事实评测定案）："
                         "model2=模型 argmax 且只在「，/。」两类里选"
                         "（评测集内部切点 70.16%%，旧版固定「，」仅 51.30%%）；"
                         "fixed=固定「，」（复现旧行为，便于 A/B 回退）")
    args = ap.parse_args()
    if args.fill_npz:
        global FILL_NPZ
        FILL_NPZ = args.fill_npz
    stage_punct(args.model, args.out, args.limit, args.bnd, args.density,
                args.pair_mode, args.audit, args.bottom_punct,
                bottom_punct_last=(args.bottom_punct_last == "on"),
                split_source=args.split_source,
                fill_missing=(args.fill_missing == "on"),
                grid_punct=args.grid_punct)


if __name__ == "__main__":
    main()
