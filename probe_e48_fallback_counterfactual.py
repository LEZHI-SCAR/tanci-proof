# -*- coding: utf-8 -*-
"""E-48 兜底规则的**反事实评测**框架。

════════════════════════════════════════════════════════════════════
问题
----
兜底段（`model` 56,986 + `grid` 16,748 = 73,734 段，占全书 12.14%）
按定义**在底本里找不到对应标点** ⇒ 无法直接评测其对错。

⇒ 若要改进兜底规则，就必须先有一个**能判定对错**的评测集。

════════════════════════════════════════════════════════════════════
解法：**留出反事实**（counterfactual hold-out）
--------------------------------------------------
把「有底本真值的段」**人为剥夺底本**，逼它走兜底路径，
再与**同一个段的底本真值**比对 ⇒ 得到兜底规则的**真实准确率**。

★ 关键：真值来自**同一段**（不是同类段），所以不引入任何分布假设。
★ 关键：评测的是**生产代码路径**（复用 build_lhm_teng3 的判定逻辑），
  不另写实现 —— 避免口径漂移（教训 #23）。

评测集构造
----------
从审计表中筛出 `role ∈ {bottom, bottom_last}` 的段（87.86%）：
  ① 该段在底本里**确实**有标点（真值来源）
  ② 该段的**列末位置**可定位（能取到模型概率）
把它们的底本真值「藏起来」，让兜底规则去猜 ⇒ 逐段比对。

可评测的兜底规则（都只依赖列内/行内信息，不依赖底本）
------------------------------------------------------
  R0  现状：末段取模型 4 类 argmax；grid 内部切点固定「，」
  R1  grid 内部切点改用**模型 argmax**（而非固定「，」）
  R2  grid 内部切点按**段序奇偶**定「，/。」（弹词联体例）
      ⚠️ 但联体例不能用作基准（循环论证，陷阱 34）——
         故只作为**被测规则**，真值仍取底本文件内真实标点。
  R3  末段类型加**先验**（如按全书标点分布做 logit 平移）

本脚本只做**数据准备 + 评测**，模型概率由生产脚本的
`punct_decide.char_probs_dual` 产生（同一个模型、同一个推理路径）。

════════════════════════════════════════════════════════════════════
输出
----
每条规则的逐段准确率 + 混淆矩阵 + 抽样对照
"""
import os
import re
import sys
import json
import time
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT_NPZ = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
AUDIT = os.path.join(BASE, "work", "teng3_full_fill_audit.tsv")
CACHE = os.path.join(BASE, "work", "_v98_verses_cache.npz")

import build_lhm_teng3 as PROD

grid_spans = PROD.grid_spans
VERSE_LEN = PROD.VERSE_LEN
MIN_SEG = PROD.MIN_SEG

LABELS = ["NONE", "，", "。", "？", "！"]


def main():
    t0 = time.time()
    print("载入缓存与索引 …", flush=True)
    cz = np.load(CACHE, allow_pickle=True)
    vtext_s = list(cz["vtext_s"])
    vpunct = list(cz["vpunct"])
    vlast = list(cz["vlast"])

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
    print("  韵句 %d | 对齐行 %d | 切分行 %d"
          % (len(vtext_s), len(rowidx), len(seg_verses)), flush=True)

    # ---------- 选出可评测的段 ----------
    # 目标：从审计表里找 role=bottom/bottom_last 的段，
    #       记录 (file,page,line,col,seg_idx, 该段末字在 chars 流中的位置信息)
    # chars 流的位置需要重建（补字会改变）⇒ 这里改为**离线重建**：
    #   按 production 的方式重放 chars 流，记录每列的 (st,en)。
    print("重建 chars 流（与生产同口径：含 Tier1 补字）…", flush=True)
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"),
                       encoding="utf-8"))
    pages = d["pages"]
    fill_idx = PROD.load_fill_table()
    print("  补字表 %d 行" % (len(fill_idx) if fill_idx else 0), flush=True)

    # 按文件分组，与生产一致
    by_file = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        by_file.setdefault(pg["f"], []).append((pi, pg))

    # 只取前 N 个文件做评测（全书跑模型推理太慢；子集足够做统计判定）
    LIMIT_FILES = int(os.environ.get("E48_FILES", "8"))
    HAN = PROD.HAN

    # 收集评测样本
    samples = []          # (file, page, line, col, seg_idx, truth, seg_kind, nseg, text)
    col_ctx = {}          # (file,page,line,col) -> (chars_start, chars_end, segs, vlist)
    files_done = 0
    for fname, pgs in by_file.items():
        if files_done >= LIMIT_FILES:
            break
        files_done += 1
        cols = []
        for pi, pg in pgs:
            for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
                cols.append((t, k, pi, li))
        chars = []
        spans = []
        colmeta = []
        for t, k, pi, li in cols:
            st = len(chars)
            if fill_idx is not None and k in ("text", "t"):
                add = fill_idx.get((pi, li))
                if add:
                    han = HAN.findall(t)
                    for pos, ch, bj in sorted(add, key=lambda x: (-x[0], -x[2])):
                        if 0 <= pos <= len(han):
                            han.insert(pos, ch)
                    t = "".join(han)
            chars.extend(HAN.findall(t))
            spans.append((st, len(chars) - 1, k))
            colmeta.append((pi, li))
        # 该文件的列信息
        file_cols = {}
        for ci, (st, en, k) in enumerate(spans):
            if k not in ("text", "t"):
                continue
            pi, li = colmeta[ci]
            L = en - st + 1
            segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
            vlist = None
            ri = rowidx.get((pi, li))
            if ri is not None:
                if len(segs) == 1:
                    v = int(row2v[ri])
                    if v >= 0:
                        vlist = [v]
                else:
                    sv = seg_verses.get(ri)
                    if sv and len(sv) == len(segs):
                        vlist = [v for (_s, _e, v) in sv]
            file_cols[(pi, li, ci)] = (st, en, segs, vlist)
        # 存下（后续推理用）
        col_ctx[fname] = (chars, spans, colmeta, file_cols)

    print("  已重建 %d 个文件的 chars 流" % files_done, flush=True)

    # ---------- 从审计表取这些文件的段 ----------
    want_files = set(col_ctx.keys())
    print("扫描审计表筛评测样本 …", flush=True)
    cand = []
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            if q[0] not in want_files:
                continue
            pi = int(q[1]); li = int(q[2]); ci = int(q[3])
            L = int(q[4]); nseg = int(q[5])
            puncts = q[6].split("|"); roles = q[7].split("|")
            info = col_ctx[q[0]][3].get((pi, li, ci))
            if info is None:
                continue
            st, en, segs, vlist = info
            for si in range(len(roles)):
                if roles[si] not in ("bottom", "bottom_last"):
                    continue
                if vlist is None or si >= len(vlist):
                    continue
                v = vlist[si]
                truth = vpunct[v] if v < len(vpunct) else ""
                if not truth:
                    continue
                cand.append((q[0], pi, li, ci, si, truth, roles[si],
                             len(segs), si == len(segs) - 1, v))
    print("  可评测样本 %d 段" % len(cand), flush=True)

    # ---------- 模型推理 ----------
    print("加载标点模型 …", flush=True)
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR

    mdl = os.path.join(BASE, "models", "punct_bert_p10.pt")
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
    torch.set_num_threads(8)

    # 按文件分组推理
    probs = {}      # (file, pi, li, ci, si) -> 4 类概率
    t2 = time.time()
    for fname, (chars, spans, colmeta, file_cols) in col_ctx.items():
        if not chars:
            continue
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, chars, max_len=256, stride=224, batch=24)
        for (pi, li, ci), (st, en, segs, vlist) in file_cols.items():
            for si, (s0, s1) in enumerate(segs):
                # 段末字在 chars 流中的绝对位置
                p_abs = st + s1 - 1
                if 0 <= p_abs < len(tp):
                    probs[(fname, pi, li, ci, si)] = tp[p_abs][1:].copy()
        print("  %s 推理完（%.1fs）" % (fname[:22], time.time() - t2), flush=True)

    # ---------- 评测 ----------
    def argmax_label(p4):
        return LABELS[int(np.argmax(p4)) + 1]

    res = collections.defaultdict(lambda: collections.Counter())
    conf = collections.defaultdict(lambda: collections.Counter())
    samples_out = []
    for (fname, pi, li, ci, si, truth, role, nseg, is_last, v) in cand:
        p4 = probs.get((fname, pi, li, ci, si))
        if p4 is None:
            continue
        # ---- R0 现状 ----
        if is_last:
            r0 = argmax_label(p4)
        else:
            r0 = "，"
        # ---- R1 内部切点改用模型 argmax ----
        r1 = argmax_label(p4)
        # ---- R2 内部切点按段序奇偶 ----
        r2 = "，" if (si % 2 == 0) else "。"
        # ---- R3 模型 argmax + 全书先验平移（先验由本评测集自身统计 ⇒ 仅作参考）----
        res["R0_现状"][(truth, r0)] += 1
        res["R1_内部用模型"][(truth, r1)] += 1
        res["R2_内部按奇偶"][(truth, r2)] += 1
        if len(samples_out) < 15 and nseg > 1:
            samples_out.append((fname, pi, li, ci, si, truth, r0, r1, r2, is_last))

    print()
    print("=" * 72)
    print("E-48 兜底规则反事实评测（留出反事实：隐藏底本，逼走兜底路径）")
    print("=" * 72)
    print("评测样本 %d 段（来自 role=bottom/bottom_last，即**有**底本真值的段）"
          % sum(len(v) for v in res.values()) // 3)
    print()
    for name in ("R0_现状", "R1_内部用模型", "R2_内部按奇偶"):
        cc = res[name]
        tot = sum(cc.values())
        ok = sum(v for (t, p), v in cc.items() if t == p)
        print("【%s】准确率 %d/%d = %.2f%%" % (name, ok, tot, ok / max(tot, 1) * 100))
        # 混淆矩阵
        truths = sorted(set(t for (t, _p) in cc))
        print("     真值↓ 预测→  " + "".join("%8s" % t for t in LABELS[1:]))
        for t in truths:
            row = "     %-8s " % t
            for p in LABELS[1:]:
                row += "%8d" % cc.get((t, p), 0)
            print(row)
        print()

    # 按「是否末段」拆
    print("【按段位拆分：末段 vs 内部切点】")
    for name in ("R0_现状", "R1_内部用模型", "R2_内部按奇偶"):
        last_ok = last_n = int_ok = int_n = 0
        for (fname, pi, li, ci, si, truth, role, nseg, is_last, v) in cand:
            p4 = probs.get((fname, pi, li, ci, si))
            if p4 is None:
                continue
            if is_last:
                pred = argmax_label(p4)
                last_n += 1
                if pred == truth:
                    last_ok += 1
            else:
                int_n += 1
                if name == "R1_内部用模型":
                    pred = argmax_label(p4)
                elif name == "R2_内部按奇偶":
                    pred = "，" if (si % 2 == 0) else "。"
                else:
                    pred = "，"
                if pred == truth:
                    int_ok += 1
        print("  %-16s 末段 %d/%d=%.2f%%   内部切点 %d/%d=%.2f%%"
              % (name, last_ok, last_n, last_ok / max(last_n, 1) * 100,
                 int_ok, int_n, int_ok / max(int_n, 1) * 100))
    print()
    print("【样本对照】（nseg>1 的段）")
    for s in samples_out:
        print("  %s p%d l%d c%d 段%d(%s) 真值「%s」 R0「%s」 R1「%s」 R2「%s」"
              % (s[0][:14], s[1], s[2], s[3], s[4],
                 "末段" if s[8] else "内部", s[5], s[6], s[7], s[8] and s[8] or s[8]))
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
