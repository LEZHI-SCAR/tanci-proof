# -*- coding: utf-8 -*-
"""E-48b 兜底规则**反事实评测**（修正版）。

════════════════════════════════════════════════════════════════════
为什么需要反事实评测
------------------
兜底段（`model` 56,986 + `grid` 16,748 = 73,734 段，占全书 12.14%）
按定义**在底本里找不到对应标点** ⇒ 无法直接评测其对错。
⇒ 若要改进兜底规则，就必须先有一个**能判定对错**的评测集。

解法：**留出反事实**（counterfactual hold-out）
----------------------------------------------
把「有底本真值的段」**人为剥夺底本**，逼它走兜底路径，
再与**同一个段的底本真值**比对 ⇒ 得到兜底规则的**真实准确率**。

★ 真值来自**同一段**（不是同类段）⇒ 不引入任何分布假设。
★ 评测走**生产代码路径**（复用 build_lhm_teng3 的切分/取概率逻辑），
  不另写实现 —— 避免口径漂移（教训 #23）。

════════════════════════════════════════════════════════════════════
★ E-48 原框架的三处口径缺陷（本版修正）
════════════════════════════════════════════════════════════════════
缺陷 1【真值被生产映射污染】
  原版真值 = `vpunct[vlist[si]]` —— 而 `vlist[si]` **正是生产端用来取标点的
  那个韵句号**。可 E-47 已证实：R2 串列有 16,481 列「段数相等但边界不同」，
  此时 `vlist[si]` 与列文本**实际不对应**（张冠李戴）。
  ⇒ 用它当真值，等于**用生产自己的错误答案当标准答案**。
  本版双真值：
    truth_prod = `vpunct[vlist[si]]`  （生产实际用的那个，覆盖 100%）
    truth_best = 内容最佳匹配韵句的标点（**独立于生产映射**）
  并报告二者**分歧率** = 张冠李戴的直接规模。

缺陷 2【R2 内部切点的真值不可靠，且规则评测对象错位】
  规则主要作用于**内部切点**（si < nseg-1），而这类段的真值恰恰
  最容易被边界错配污染 ⇒ 必须把**边界相符/不符**分开统计。

缺陷 3【样本只取前 8 册，不具代表性】
  原版 `LIMIT_FILES=8` 取的是**前 8 个文件**（= 前 4 册正文+附册）。
  本版改为**跨全书等距抽样**（默认 12 个文件，跨 186 个文件均匀分布），
  并按**文件奇偶半分**做「选规则 / 验证」隔离，避免过拟合。

════════════════════════════════════════════════════════════════════
可评测的兜底规则（只依赖列内/行内信息，不依赖底本标点）
------------------------------------------------------
  R0  现状：末段取模型 4 类 argmax；内部切点固定「，」
  R1  内部切点也用模型 argmax
  R2  内部切点按**列内段序奇偶**定「，/。」
  R3  内部切点用模型 argmax，但**只在「，/。」两类里选**
  R4  内部切点恒「。」
  R5  末段恒「。」
  R6  内部切点按**韵句号奇偶**定「，/。」（上句/下句体例）
     ★ 韵句号来自**对齐表**（非底本标点）⇒ 兜底时同样可用
  ⚠️ 联体例**不能用作基准**（循环论证）—— 故只作**被测规则**，
     真值仍取底本文件内真实标点。

模型概率由 `punct_decide.char_probs_dual` 产生（同一模型、同一推理路径）。

════════════════════════════════════════════════════════════════════
★ 重要口径警告（结果解读必读）
────────────────────────────
评测集 = 生产中**成功拿到底本标点**的段（bottom / bottom_last）。
而真实兜底段 = **底本取不到**的段，其根因（E-46）多为
  B 韵句未对齐 41.45% / E R2无sv 26.87% / A 无对齐行 17.85%
⇒ 真实兜底段的**文本质量大概率低于评测集**（对齐失败 ⇒ OCR 更脏）
⇒ 本评测给出的准确率应视为**上界**。
本脚本同时输出两种真值口径的差异与分段结果，供交叉判断。

════════════════════════════════════════════════════════════════════
输出
----
各规则逐段准确率 + 按段位拆分 + 真值来源拆分 + 混淆矩阵
+ 选规则/验证集隔离 + 张冠李戴规模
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
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")

import build_lhm_teng3 as PROD

grid_spans = PROD.grid_spans
VERSE_LEN = PROD.VERSE_LEN
HAN = PROD.HAN

P4 = ["，", "。", "？", "！"]
RULES = ["R0_现状", "R1_内部用模型", "R2_内部按段序奇偶",
         "R3_内部模型限2类", "R4_内部恒句号", "R5_末段恒句号",
         "R6_内部按韵句号奇偶A", "R7_内部按韵句号奇偶B"]

# ★ E-56 新增：置信度门控规则族 R8(θ)
#   动机：E-55 甲类里 R3 唯一失手的那条（#17「今勒宝卿马两翼」），
#   模型概率是「，0.400 / 。0.593」⇒ **接近五五开**。
#   ⇒ 猜想：**低置信度时模型不如恒「，」** ⇒ 按置信度分档可能更优。
THETAS = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
R8_RULES = ["R8_门控%.2f" % t for t in THETAS]
RULES_ALL = RULES + R8_RULES


def predict_gate(p4, theta):
    """置信度门控：max(p[「，」], p[「。」]) < theta ⇒ 退回「，」；否则 argmax 限 2 类。"""
    p2 = p4[0:2]
    if float(max(p2)) < theta:
        return "，"
    return P4[int(np.argmax(p2))]



def pos_rate(a, b):
    """**对位一致率**：逐格比 a[i] 与 b[i]，不许跳格。

    ★ 记忆教训 #56：用 LCS 会造出 44% 的假平手，必须用对位一致率。
      分母用 min(len) —— 长度不同表示至少一方缺字。
    """
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / n


def predict(rule, s):
    """给定规则与样本，算出预测标点。

    s = (fname, pi, li, ci, si, truth_prod, truth_best, role, nseg,
         is_last, A, v_prod, best_v, best_r, p4, bmatch)
    """
    p4 = s[14]
    is_last = s[9]
    si = s[4]
    v_prod = s[11]
    if rule == "R0_现状":
        return argmax_lab(p4) if is_last else "，"
    if rule == "R1_内部用模型":
        return argmax_lab(p4)
    if rule == "R2_内部按段序奇偶":
        return argmax_lab(p4) if is_last else ("，" if (si % 2 == 0) else "。")
    if rule == "R3_内部模型限2类":
        return argmax_lab(p4) if is_last else argmax_lab_2(p4)
    if rule == "R4_内部恒句号":
        return argmax_lab(p4) if is_last else "。"
    if rule == "R5_末段恒句号":
        return "。" if is_last else argmax_lab(p4)
    if rule == "R6_内部按韵句号奇偶A":
        # 韵句号奇 ⇒ 上句 ⇒ 「，」；偶 ⇒ 下句 ⇒ 「。」
        return argmax_lab(p4) if is_last else ("，" if (v_prod % 2 == 1) else "。")
    if rule == "R7_内部按韵句号奇偶B":
        return argmax_lab(p4) if is_last else ("，" if (v_prod % 2 == 0) else "。")
    if rule.startswith("R8_门控"):
        theta = float(rule.split("门控")[1])
        if is_last:
            return argmax_lab(p4)
        return predict_gate(p4, theta)
    raise ValueError(rule)


def argmax_lab(p4):
    return P4[int(np.argmax(p4))]


def argmax_lab_2(p4):
    """只在「，/。」两类里取 argmax。"""
    return P4[int(np.argmax(p4[0:2]))]


def main():
    t0 = time.time()
    print("载入底本韵句缓存 …", flush=True)
    cz = np.load(CACHE, allow_pickle=True)
    vpunct = list(cz["vpunct"])
    vlast = list(cz["vlast"])
    vtext_s = list(cz["vtext_s"])
    print("  韵句 %d 条" % len(vtext_s), flush=True)

    print("载入对齐/切分表 …", flush=True)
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
    print("  对齐行 %d | 有切点行 %d" % (len(rowidx), len(seg_verses)), flush=True)

    # ---------------- 选样本文件（跨全书等距抽样）----------------
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    by_file = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        by_file.setdefault(pg["f"], []).append((pi, pg))
    all_files = list(by_file.keys())
    NFILE = int(os.environ.get("E48_FILES", "12"))
    if NFILE >= len(all_files):
        pick = all_files
    else:
        step = len(all_files) / float(NFILE)
        pick = [all_files[int(i * step)] for i in range(NFILE)]
    want_files = set(pick)
    n_fujian = sum(1 for f in pick if "附册" in f)
    print("  底稿 %d 文件 ⇒ 抽样 %d 个（正文 %d / 附册 %d）"
          % (len(all_files), len(pick), len(pick) - n_fujian, n_fujian), flush=True)

    # ---------------- 读审计表（只留抽样文件）----------------
    print("扫描审计表 …", flush=True)
    rows = collections.defaultdict(list)
    n_all = 0
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            n_all += 1
            if q[0] in want_files:
                rows[q[0]].append(q)
    print("  审计表 %d 列 ⇒ 命中 %d 列" % (n_all, sum(len(v) for v in rows.values())),
          flush=True)

    # ---------------- 重建 chars 流 + 取模型概率 ----------------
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

    fill_idx = PROD.load_fill_table()
    print("  补字表 %d 行" % (len(fill_idx) if fill_idx else 0), flush=True)

    from opencc import OpenCC
    cc = OpenCC("t2s")

    samples = []
    seg_bnd = collections.Counter()
    t2 = time.time()
    done = 0
    for fname in pick:
        pgs = by_file[fname]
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
        if not chars:
            continue
        tp, _bp, _valid = punct_decide.char_probs_dual(
            model, tok, chars, max_len=256, stride=224, batch=24)

        colmap = {}
        for ci, (st, en, k) in enumerate(spans):
            if k not in ("text", "t"):
                continue
            pi, li = colmeta[ci]
            L = en - st + 1
            segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
            vlist = None
            bmatch = True          # R1 单段 ⇒ 无边界问题，恒「相符」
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
                        bmatch = (grid_spans(L) == [(s, e) for (s, e, _v) in sv])
            colmap[(pi, li, ci)] = (st, en, segs, vlist, bmatch)

        for q in rows[fname]:
            pi = int(q[1]); li = int(q[2]); ci = int(q[3])
            L = int(q[4]); nseg = int(q[5])
            roles = q[7].split("|"); text = q[8]
            info = colmap.get((pi, li, ci))
            if info is None:
                continue
            st, en, segs, vlist, bmatch = info
            if vlist is None:
                continue
            han = HAN.findall(text)
            if len(han) != L:
                continue
            for si in range(len(roles)):
                if roles[si] not in ("bottom", "bottom_last"):
                    continue
                if si >= len(vlist) or si >= len(segs):
                    continue
                v_prod = vlist[si]
                if v_prod < 0 or v_prod >= len(vpunct):
                    continue
                truth_prod = vpunct[v_prod]
                if not truth_prod:
                    continue
                s0, s1 = segs[si]
                A = cc.convert("".join(han[s0:s1]))
                if not A:
                    continue
                cand = set()
                for v in vlist:
                    for dv in range(-3, 4):
                        vv = v + dv
                        if 0 <= vv < len(vtext_s) and vtext_s[vv]:
                            cand.add(vv)
                best_v = None
                best_r = -1.0
                for vv in sorted(cand):
                    r = pos_rate(A, vtext_s[vv])
                    if r > best_r:
                        best_r = r
                        best_v = vv
                truth_best = ""
                if best_v is not None and best_r > 0:
                    truth_best = vpunct[best_v] if best_v < len(vpunct) else ""
                p_abs = st + s1 - 1
                p4 = tp[p_abs][1:].copy() if 0 <= p_abs < len(tp) else None
                is_last = (si == len(segs) - 1)
                seg_bnd[("边界相符" if bmatch else "边界不符",
                         "末段" if is_last else "内部")] += 1
                samples.append((fname, pi, li, ci, si, truth_prod, truth_best,
                                roles[si], nseg, is_last, A, v_prod, best_v,
                                best_r, p4, bmatch))
        done += 1
        print("  [%d/%d] %s  %.1fs" % (done, len(pick), fname[:18], time.time() - t2),
              flush=True)

    print("  样本 %d 段（%.1fs）" % (len(samples), time.time() - t2), flush=True)

    # ---- 样本落盘（供后续离线分析，避免重复跑 21 分钟）----
    samp_path = os.path.join(BASE, "work", "e56_samples.tsv")
    with open(samp_path, "w", encoding="utf-8") as f:
        f.write("file\tpage\tline\tcol\tseg\ttruth_prod\ttruth_best\trole\tnseg\t"
                "is_last\tseg_text\tv_prod\tbest_v\tbest_r\t"
                "p_comma\tp_period\tp_q\tp_excl\tbmatch\n")
        for s in samples:
            (fname, pi, li, ci, si, tp_, tb_, role, nseg, is_last, A,
             v_prod, best_v, best_r, p4, bmatch) = s[:16]
            f.write("%s\t%d\t%d\t%d\t%d\t%s\t%s\t%s\t%d\t%d\t%s\t%d\t%d\t%.4f\t"
                    "%.4f\t%.4f\t%.4f\t%.4f\t%d\n"
                    % (fname, pi, li, ci, si, tp_, tb_, role, nseg,
                       1 if is_last else 0, A, v_prod, best_v, best_r,
                       p4[0], p4[1], p4[2], p4[3], 1 if bmatch else 0))
    print("  样本已落盘：%s" % samp_path, flush=True)

    # ---------------- 评测 ----------------
    def run(subset, truth_key, tag, show_cm=True):
        res = collections.defaultdict(collections.Counter)
        n_used = 0
        for s in subset:
            truth = s[5] if truth_key == "prod" else s[6]
            if not truth or s[14] is None:
                continue
            for nm in RULES_ALL:
                res[nm][(truth, predict(nm, s))] += 1
            n_used += 1
        print()
        print("─" * 72)
        print("【%s】有效样本 %d 段" % (tag, n_used))
        print("─" * 72)
        base_ok = base_n = 0
        scores = {}
        for nm in RULES_ALL:
            cc_ = res[nm]
            tot = sum(cc_.values())
            ok = sum(v for (t, p), v in cc_.items() if t == p)
            scores[nm] = ok / max(tot, 1)
            if nm == "R0_现状":
                base_ok, base_n = ok, tot
            print("  %-22s %7d/%-7d = %6.2f%%   Δ %+.2f"
                  % (nm, ok, tot, ok / max(tot, 1) * 100,
                     (ok / max(tot, 1) - base_ok / max(base_n, 1)) * 100))
        if show_cm:
            best_nm = max(scores, key=lambda k: scores[k])
            for nm in ("R0_现状", best_nm):
                cc_ = res[nm]
                print("     [%s] 混淆矩阵  真值↓ 预测→" % nm)
                truths = sorted(set(t for (t, _p) in cc_))
                print("     %-8s" % "" + "".join("%9s" % t for t in P4))
                for t in truths:
                    row = "     %-8s " % t
                    for p in P4:
                        row += "%9d" % cc_.get((t, p), 0)
                    print(row)
        return scores

    # 全样本
    run(samples, "prod", "真值=生产实际取的标点（覆盖 100%，但映射可能错）")
    run(samples, "best", "真值=内容最佳匹配韵句的标点（独立于生产映射）")

    # 按段位拆
    print()
    print("=" * 72)
    print("【按段位拆分】（真值=内容最佳匹配）")
    print("=" * 72)
    for grp, want in (("末段", True), ("内部切点", False)):
        sub = [s for s in samples if s[9] == want]
        print("  ── %s ──" % grp)
        for nm in RULES:
            ok = n = 0
            for s in sub:
                truth = s[6]
                if not truth or s[14] is None:
                    continue
                n += 1
                if predict(nm, s) == truth:
                    ok += 1
            print("     %-22s %6d/%-6d = %6.2f%%" % (nm, ok, n, ok / max(n, 1) * 100))

    # 按边界拆
    print()
    print("=" * 72)
    print("【按边界相符/不符拆分】（真值=内容最佳匹配，仅 R2 内部切点）")
    print("=" * 72)
    for bm, bname in ((True, "边界相符"), (False, "边界不符")):
        sub = [s for s in samples if s[15] == bm and not s[9]]
        print("  ── %s（%d 段）──" % (bname, len(sub)))
        for nm in RULES:
            ok = n = 0
            for s in sub:
                truth = s[6]
                if not truth or s[14] is None:
                    continue
                n += 1
                if predict(nm, s) == truth:
                    ok += 1
            print("     %-22s %6d/%-6d = %6.2f%%" % (nm, ok, n, ok / max(n, 1) * 100))

    # 选规则 / 验证集隔离
    print()
    print("=" * 72)
    print("【选规则 / 验证集隔离】（按抽样文件奇偶半分；真值=内容最佳匹配）")
    print("=" * 72)
    # ★ 按**文件**切分（不是按样本序号）—— 同文件内的段高度相关，
    #   按序号切会造成信息泄漏 ⇒ 验证集偏乐观。
    fa = set(pick[0::2])
    fb = set(pick[1::2])
    half_a = [s for s in samples if s[0] in fa]
    half_b = [s for s in samples if s[0] in fb]
    sc_a = run(half_a, "best", "选规则集 A（%d 个文件）" % len(fa), show_cm=False)
    sc_b = run(half_b, "best", "验证集 B（%d 个文件）" % len(fb), show_cm=False)
    print()
    print("  【选规则集 A 的最优规则 → 验证集 B 的表现】")
    bestA = max(sc_a, key=lambda k: sc_a[k])
    for nm in RULES_ALL:
        print("     %-22s A %.2f%%   B %.2f%%" % (nm, sc_a[nm] * 100, sc_b[nm] * 100))
    print("     ⇒ A 上最优：%s" % bestA)

    # ═══════════════ E-56 核心：① 换真值口径 ② 置信度门控 θ 扫描 ═══════════════
    print()
    print("=" * 72)
    print("【E-56-① 真值口径修正：用 truth_prod（底本直取）重评】")
    print("  ★ E-48b 用的是 truth_best（内容最佳匹配）作真值，")
    print("    但 E-55 乙类抽读 8 条已证明 **truth_best 不可靠**（8/8 不可靠）")
    print("  ⇒ 必须用 truth_prod（底本直取真值）复核规则排序。")
    print("=" * 72)
    sc_a_p = run(half_a, "prod", "选规则集 A（truth_prod）", show_cm=False)
    sc_b_p = run(half_b, "prod", "验证集 B（truth_prod）", show_cm=False)
    print()
    print("  【规则排序对照：truth_best vs truth_prod】")
    print("     %-22s %8s %8s %8s %8s" % ("规则", "A(best)", "B(best)", "A(prod)", "B(prod)"))
    for nm in RULES_ALL:
        print("     %-22s %7.2f%% %7.2f%% %7.2f%% %7.2f%%"
              % (nm, sc_a[nm] * 100, sc_b[nm] * 100,
                 sc_a_p[nm] * 100, sc_b_p[nm] * 100))
    bestA_p = max(sc_a_p, key=lambda k: sc_a_p[k])
    print("     ⇒ truth_best 口径 A 最优：%s" % max(sc_a, key=lambda k: sc_a[k]))
    print("     ⇒ truth_prod 口径 A 最优：%s" % bestA_p)

    print()
    print("=" * 72)
    print("【E-56-② 内部切点专评 + 置信度门控 θ 扫描】（truth_prod 口径）")
    print("=" * 72)

    def eval_internal(subset, tag, only_bmatch=False):
        """只在**内部切点**（非末段）上评；only_bmatch=True 时只看**边界相符**的段。"""
        out = {}
        cnt = collections.defaultdict(collections.Counter)
        n_used = 0
        n_all = 0
        for s in subset:
            truth = s[5]                      # truth_prod
            if not truth or s[14] is None:
                continue
            if s[9]:                          # is_last ⇒ 末段，跳过
                continue
            n_all += 1
            if only_bmatch and not s[15]:     # bmatch
                continue
            n_used += 1
            for nm in RULES_ALL:
                cnt[nm][(truth, predict(nm, s))] += 1
        for nm in RULES_ALL:
            cc_ = cnt[nm]
            tot = sum(cc_.values())
            ok = sum(v for (t, p), v in cc_.items() if t == p)
            out[nm] = (ok, tot, ok / max(tot, 1))
        scope = "边界相符" if only_bmatch else "全部"
        print()
        print("  ── %s：内部切点（%s）有效样本 %d 段（母集 %d）──"
              % (tag, scope, n_used, n_all))
        base = out["R0_现状"]
        r3 = out["R3_内部模型限2类"]
        print("     %-22s %6.2f%%   Δ vs R0 %+.2f 点" % ("R0_现状", base[2] * 100, 0))
        print("     %-22s %6.2f%%   Δ vs R0 %+.2f 点  ★当前生产"
              % ("R3_内部模型限2类", r3[2] * 100, (r3[2] - base[2]) * 100))
        for nm in R8_RULES:
            o = out[nm]
            mark = ""
            if o[2] > r3[2] + 0.001:
                mark = "  ← 优于 R3"
            print("     %-22s %6.2f%%   Δ vs R0 %+.2f 点   Δ vs R3 %+.2f 点%s"
                  % (nm, o[2] * 100, (o[2] - base[2]) * 100,
                     (o[2] - r3[2]) * 100, mark))
        best = max(R8_RULES + ["R3_内部模型限2类"], key=lambda k: out[k][2])
        print("     ⇒ 本组最优：%s（%.2f%%）" % (best, out[best][2] * 100))
        return out

    ia = eval_internal(half_a, "选规则集 A")
    ib = eval_internal(half_b, "验证集 B")
    print()
    print("  ★ 门控规则的**跨集复现性**（A 上选、到 B 上验）：")
    best_a = max(R8_RULES + ["R3_内部模型限2类"], key=lambda k: ia[k][2])
    print("     A 上最优 %s：内部切点 A %.2f%% → B %.2f%%（R3 的 B 值 %.2f%%）"
          % (best_a, ia[best_a][2] * 100, ib[best_a][2] * 100,
             ib["R3_内部模型限2类"][2] * 100))
    d_b = (ib[best_a][2] - ib["R3_内部模型限2类"][2]) * 100
    print("     ⇒ 在验证集 B 上，门控最优规则相对 R3 的差：%+.2f 点 %s"
          % (d_b, "（可复现 ⇒ 值得改生产）" if d_b > 0.5
             else "（不可复现 ⇒ 维持 R3）"))

    # ═══════════════ E-57：只看「边界相符」的内部切点（映射可信 ⇒ 真值可信）═══
    print()
    print("=" * 72)
    print("【E-57 「边界相符」子集专评】")
    print("  ★ 动机：全部内部切点样本里「边界不符」（映射存疑）占 69.6%")
    print("    ⇒ 那部分的真值本身不可靠 ⇒ 全体口径的收益是**上界**。")
    print("  ★ 只看边界相符的段 ⇒ 韵句映射可信 ⇒ 真值可信 ⇒ 得到更可信的估计。")
    print("=" * 72)
    ia2 = eval_internal(half_a, "选规则集 A", only_bmatch=True)
    ib2 = eval_internal(half_b, "验证集 B", only_bmatch=True)
    print()
    print("  ★ 上下界汇总（内部切点，truth_prod 口径）：")
    for tagA, tagB, oa, ob in (("全部", "全部", ia, ib),
                               ("边界相符", "边界相符", ia2, ib2)):
        r0a = oa["R0_现状"][2] * 100
        r3a = oa["R3_内部模型限2类"][2] * 100
        r0b = ob["R0_现状"][2] * 100
        r3b = ob["R3_内部模型限2类"][2] * 100
        print("     【%s】R0→R3：A %.2f%% → %.2f%%（%+.2f 点）  |  "
              "B %.2f%% → %.2f%%（%+.2f 点）"
              % (tagA, r0a, r3a, r3a - r0a, r0b, r3b, r3b - r0b))

    # 张冠李戴规模
    print()
    print("=" * 72)
    print("【真值分歧率 = 张冠李戴规模（truth_prod vs truth_best）】")
    print("=" * 72)
    n_cmp = n_diff = 0
    diff_by = collections.Counter()
    for s in samples:
        if not s[6]:
            continue
        n_cmp += 1
        if s[5] != s[6]:
            n_diff += 1
            diff_by[("边界相符" if s[15] else "边界不符",
                     "末段" if s[9] else "内部")] += 1
    if n_cmp:
        print("  可比 %d 段，分歧 %d 段 = %.2f%%" % (n_cmp, n_diff, n_diff / n_cmp * 100))
        for k, v in sorted(diff_by.items()):
            print("     %-10s %-8s %7d" % (k[0], k[1], v))
    print()
    print("【R2 边界相符/不符 × 段位 的样本分布】")
    for k, v in sorted(seg_bnd.items()):
        print("     %-10s %-8s %7d" % (k[0], k[1], v))
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
