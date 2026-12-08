# -*- coding: utf-8 -*-
"""**刻本「相位自适应」格律标点管线**（栏级 OCR → 相位自适应格律候选 → 模型标点）。

为什么需要「相位自适应」
------------------------
E-60 在 1998 **排印本**上定案的是「行从联首开始 ⇒ 相位 0」的固定格律候选。
但**刻本栏不是从联首开始**：
  * 竖排刻本的**栏是连续阅读的**（栏 N 末尾接栏 N+1 开头），
  * 一栏平均 18~19 字 ≈ 2.6 个韵句 ⇒ 栏内联首相位未知（在 0~6 之间）。

若照搬相位 0，格律候选会整体错位 ⇒ 断句必错。
⇒ 本脚本改为：**先用模型自由落点反推每栏的相位，再用该相位的格律位做硬约束**。

算法（每栏独立）
----------------
  1. 模型自由落点   F = { i : bp[i, 概率≥th_free] }
  2. 枚举相位 r ∈ 0..6，格律联末位 G_r = { r+6, r+13, r+20, … } ∩ [0, L-1]
  3. 覆盖率 cover(r) = |F ∩ G_r| / max(1, |F|) ⇒ 取最优 r
  4. 最终落点 = F ∩ G_best（模型在格律位上的落点）
     - 若为空 ⇒ 取 G_best 中 bp 最大且 ≥th_cand 的位（模型弱，仍遵守格律）
     - 若 |F| 过少（< 2）⇒ 相位不可信 ⇒ **退化为自由断句**（标记为散文域）
  5. 标点类型 = 模型类型头 argmax（，。？！）；置信 < type_floor ⇒ 记「待核」

输出
----
  * `--out`   成品文本（每栏一行，栏内带标点）
  * `--report` JSON 报告（含相位分布、覆盖率分布、各域占比）

用法
----
  "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \\
      build_jie_punct2.py --spec zaizaotian_dg \\
          --out "D:/文稿夹/新书/再造天-機械校對版.txt"
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT          # noqa: E402
from build_jie_punct import load_columns   # noqa: E402

STEP = 7


def grid_ends(L, phase):
    """给定栏长 L 与相位 r（栏内第 r 位是联首，0-based），返回联末位集合。

    联首位 = r + 7m (m ≥ 0)；联末位 = 联首位 + 6 = r + 6 + 7m。
    """
    out = []
    p = phase + 6
    while p < L:
        out.append(p)
        p += STEP
    return out


def pick_phase(col_len, free_idx, th_free):
    """逐栏独立定相位（保留作对照）。返回 (phase, cover, n_free, mode)"""
    nF = len(free_idx)
    if nF < 2:
        return 0, 0.0, nF, "free"
    F = set(free_idx)
    best = (0, -1.0)
    for r in range(STEP):
        G = grid_ends(col_len, r)
        if not G:
            continue
        cov = len(F & set(G)) / float(nF)
        if cov > best[1]:
            best = (r, cov)
    return best[0], best[1], nF, "grid"


def pick_phase_group(groups, free_all):
    """**全局（跨栏累计）相位** —— 刻本栏是**连续阅读**的（栏 N 末尾接栏 N+1 开头），
    ⇒ 同一文件/回内，各栏的联首相位只随**累计字数**推进。

    groups  : [[(L, free_idx), ...], ...]   每个元素是一个分组（文件或回）
    free_all: 与 groups 平行的自由落点表

    对每个候选起始相位 r0 ∈ 0..6：
      全局位 g 落在联末 ⇔ (g - r0) % 7 == 6
      统计该组内全部自由落点的命中率 ⇒ 取最优 r0
    返回 (r0, 覆盖率)
    """
    best = (0, -1.0)
    for r0 in range(STEP):
        hit = tot = 0
        for grp in groups:
            cum = 0
            for (L, fidx) in grp:
                for i in fidx:
                    tot += 1
                    if (cum + i - r0) % STEP == 6:
                        hit += 1
                cum += L
        cov = hit / float(tot) if tot else -1.0
        if cov > best[1]:
            best = (r0, cov)
    return best[0], best[1]


def phase_of(cum, r0):
    """栏首（全局位 cum）在相位 r0 下的栏内相位。"""
    return (cum - r0) % STEP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--work", default=os.path.join(BASE, "books"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--th-free", type=float, default=0.80,
                    help="自由落点阈值（用于反推相位）")
    ap.add_argument("--th-cand", type=float, default=0.10,
                    help="格律位上的模型置信阈值")
    ap.add_argument("--type-floor", type=float, default=0.40)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--page-block", type=int, default=40,
                    help="每次推理合并多少页（消除逐页固定开销）")
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument("--min-page-han", type=int, default=0,
                    help="跳过全页汉字数低于此值的页（插图页/牌记/序页残页）")
    ap.add_argument("--report", default=None)
    ap.add_argument("--dump-cols", default=None,
                    help="调试：把每栏的（栏文本 / 相位 / 覆盖率 / 落点）写到该文件")
    ap.add_argument("--mode", choices=["free", "grid", "chain"], default="chain",
                    help="chain=7字链混合（默认，刻本专用）；free=纯自由断句；"
                         "grid=格律硬约束（刻本上已证不适用，仅作对照）")
    ap.add_argument("--th-low", type=float, default=0.30,
                    help="chain 模式：链上落点的弱阈值")
    ap.add_argument("--th-mid", type=float, default=0.50,
                    help="chain 模式：构成「间隔 7 对」所需的强阈值")
    ap.add_argument("--th-high", type=float, default=0.80,
                    help="chain 模式：链外落点（散文）的强阈值")
    ap.add_argument("--layout", choices=["column", "flow"], default="flow",
                    help="flow=全局连续流、在落点处换行（可读性更好）；column=每栏一行")
    ap.add_argument("--phase-mode", choices=["global", "per_col"], default="global",
                    help="global=跨栏累计定相位（默认，刻本栏连续⇒判别力强）；"
                         "per_col=逐栏独立定相位（对照）")
    ap.add_argument("--group-by", choices=["file", "page"], default="file",
                    help="global 相位的分组粒度：file=按 djvu 文件（回区间）；page=按页")
    a = ap.parse_args()

    t0 = time.time()
    pages = load_columns(a.spec, a.work)
    if not pages:
        print("★ 没有栏级 OCR 产物（%s/%s/ocr）" % (a.work, a.spec))
        return 2
    if a.limit_pages:
        pages = pages[:a.limit_pages]
    if a.min_page_han > 0:
        _before = len(pages)
        pages = [p for p in pages
                 if sum(len(c) for c in p[2]) >= a.min_page_han]
        print("页级过滤（<%d 字的页）：%d → %d 页"
              % (a.min_page_han, _before, len(pages)))
    n_col = sum(len(c) for _v, _g, c in pages)
    n_han = sum(len(x) for _v, _g, c in pages for x in c)
    print("栏 %d（%d 页）/ %d 字｜载入 %.0fs" % (n_col, len(pages), n_han, time.time() - t0))

    # ---- 模型 ----
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(os.path.join(BASE, "models", a.model), map_location="cpu")
    if isinstance(sd, dict):
        for k in ("state", "model_state", "model"):
            if k in sd:
                sd = sd[k]
                break
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(a.threads)
    print("模型：%s（%.0fs）" % (a.model, time.time() - t0))
    LAB = punct_decide.LABELS

    out_lines = []
    n_cut = n_flag = 0
    n_grid = n_free_mode = 0
    punct_cnt = collections.Counter()
    phase_cnt = collections.Counter()
    cover_all = []
    conf_all = []
    dumps = []

    # ---------- 第一遍：整本推理并缓存 ----------
    #   （global 相位需要**先看完一组的自由落点**才能定相位 ⇒ 必须两遍）
    B = max(1, a.page_block)
    TP = np.zeros((n_han, 5), dtype=np.float32)
    BP = np.zeros((n_han, 2), dtype=np.float32)
    VA = np.zeros(n_han, dtype=bool)
    col_spans = []          # [(start, end, page_idx)]
    CHARSTREAM = []         # 全局字符流（与 TP/BP/VA 同索引）
    gpos = 0
    for b0 in range(0, len(pages), B):
        grp = pages[b0:b0 + B]
        flat = []
        spans = []
        for pi, (vol, g, cols) in enumerate(grp):
            for ci, c in enumerate(cols):
                spans.append((len(flat), len(flat) + len(c)))
                flat.extend(c)
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, flat, max_len=256, stride=224, batch=24)
        blk_start = gpos                      # ★ 块起始的全局位置（固定基准）
        TP[gpos:gpos + len(flat)] = tp
        BP[gpos:gpos + len(flat)] = bp
        VA[gpos:gpos + len(flat)] = valid
        CHARSTREAM.extend(flat)
        for (s0, s1) in spans:
            col_spans.append((blk_start + s0, blk_start + s1, b0 + pi))
        gpos = blk_start + len(flat)
        if (b0 // B) % 10 == 0:
            print("  推理 %d/%d 页（%.0fs）"
                  % (min(b0 + B, len(pages)), len(pages), time.time() - t0), flush=True)
    print("推理完成：%d 字（%.0fs）" % (gpos, time.time() - t0))

    # ---------- 第二遍：定相位 + 落点 ----------
    # 逐栏的自由落点
    col_free = []
    for (s0, s1, pi) in col_spans:
        L = s1 - s0
        col_free.append([i for i in range(L) if VA[s0 + i] and BP[s0 + i, 1] >= a.th_free])

    # ---- chain 模式：在**全局连续流**上找「间隔恰为 7」的落点对（自证证据）----
    #   ★ 为什么需要它：《再造天》刻本上，模型落点落在「7 的倍数位」的比率仅 2.9%
    #     （随机期望 14.3%）⇒ 格律硬约束（E-60 在排印本上的定案）**不适用**；
    #     但全局流落点间隔 **7 字占 27%**（最高单值）⇒ 模型确实学到了 7 字句先验，
    #     只是**栏内相位随机**（刻本栏不总从联首开始）。
    #   ⇒ 改用「间隔恰为 7 的落点对」作**自证证据**（不需要假设相位）。
    #   ★ **三档链证据**（E-64 修正）：单纯的「间隔 7 对」在**散文区**会偶然命中
    #     （如「…吃完神智爽，茶，…」被切成 5 字 + 1 字 + 8 字）。
    #     ⇒ 用**链长**区分：真正的韵文栏会出现**连续多个 7 间隔**；
    #       散文栏只有偶然的一两个。
    #     强链（≥3 个连续落点，间隔 7、7）⇒ 韵文栏 ⇒ 弱阈值
    #     弱链（间隔 7 的单对）⇒ 韵散混合 ⇒ 中阈值
    #     非链 ⇒ 散文 ⇒ 强阈值
    chain_strong = chain_mid = None
    if a.mode == "chain":
        strong = BP[:, 1] >= a.th_mid
        weak = VA & (BP[:, 1] >= a.th_low)
        p1 = np.zeros(n_han, dtype=bool)
        p1[:-STEP] = weak[:-STEP] & strong[STEP:]
        p2 = np.zeros(n_han, dtype=bool)
        p2[:-2 * STEP] = p1[:-2 * STEP] & strong[2 * STEP:]
        chain_strong = np.zeros(n_han, dtype=bool)
        chain_strong[:-2 * STEP] = p2[:-2 * STEP]
        chain_strong[STEP:-STEP] |= p2[:-2 * STEP]
        chain_strong[2 * STEP:] |= p2[:-2 * STEP]
        chain_mid = p1 | np.zeros(n_han, dtype=bool)
        chain_mid[STEP:] |= p1[:-STEP]
        print("7 字链：强链（3 连）%d｜弱链（2 连）%d｜落点总数 %d"
              % (int(chain_strong.sum()), int(chain_mid.sum()), int(weak.sum())))

    # 分组（global 相位用）
    if a.phase_mode == "global" and a.mode == "grid":
        groups = []
        cur_key = None
        cur = []
        cum_map = []
        for idx, (s0, s1, pi) in enumerate(col_spans):
            vol = pages[pi][0]
            key = vol if a.group_by == "file" else pi
            if key != cur_key:
                if cur:
                    groups.append(cur)
                cur = []
                cur_key = key
            cur.append((s1 - s0, col_free[idx]))
        if cur:
            groups.append(cur)
        grp_cover = []
        for gi, grp in enumerate(groups):
            r0, cov = pick_phase_group([grp], None)
            grp_cover.append((r0, cov))
        print("分组 %d｜各组相位/覆盖率：%s"
              % (len(groups), ["%d:%.2f" % (r, c) for r, c in grp_cover[:12]]))
        phase_cnt.update(r for (r, _c) in grp_cover)
    else:
        grp_cover = None

    # 组内累计位置 → 每栏相位
    col_phase = []
    col_cover = []
    if grp_cover is not None:
        gi = -1
        cum = 0
        prev_key = None
        for idx, (s0, s1, pi) in enumerate(col_spans):
            vol = pages[pi][0]
            key = vol if a.group_by == "file" else pi
            if key != prev_key:
                gi += 1
                cum = 0
                prev_key = key
            r0, _c = grp_cover[gi]
            ph = (cum - r0) % STEP
            col_phase.append(ph)
            # 该栏覆盖率
            F = set(col_free[idx])
            G = set(grid_ends(s1 - s0, ph))
            col_cover.append(len(F & G) / float(len(F)) if F else 0.0)
            cum += (s1 - s0)
    else:
        for idx, (s0, s1, pi) in enumerate(col_spans):
            ph, cv, nF, mode = pick_phase(s1 - s0, col_free[idx], a.th_free)
            col_phase.append(ph)
            col_cover.append(cv)

    for idx, (s0, s1, pi) in enumerate(col_spans):
            L = s1 - s0
            free_idx = col_free[idx]
            phase = col_phase[idx]
            cover = col_cover[idx]
            phase_cnt[phase] += 1 if grp_cover is None else 0
            cover_all.append(cover)
            if a.mode == "chain":
                chosen = []
                for i in range(L):
                    gi = s0 + i
                    if not VA[gi]:
                        continue
                    bpv = float(BP[gi, 1])
                    if chain_strong[gi]:
                        if bpv >= a.th_low:
                            chosen.append(i)
                    elif chain_mid[gi]:
                        if bpv >= a.th_mid:
                            chosen.append(i)
                    elif bpv >= a.th_high:
                        chosen.append(i)
                n_grid += len(chosen)
                n_free_mode += (1 if not chosen else 0)
            elif a.mode == "free":
                chosen = sorted(free_idx)
                n_free_mode += 1
            else:   # grid
                if len(free_idx) >= 2:
                    n_grid += 1
                    G = set(grid_ends(L, phase))
                    chosen = sorted(set(i for i in free_idx if i in G))
                    if not chosen:
                        cand = [(float(BP[s0 + i, 1]), i) for i in G]
                        cand = [c for c in cand if c[0] >= a.th_cand]
                        if cand:
                            chosen = [max(cand)[1]]
                else:
                    n_free_mode += 1
                    chosen = sorted(free_idx)
            buf = []
            for i in range(L):
                gi = s0 + i
                ch = CHARSTREAM[gi]
                if i in chosen:
                    pmax = float(TP[gi, 1:].max())
                    cls = LAB[int(TP[gi, 1:].argmax()) + 1]
                    buf.append(ch)
                    buf.append(cls)
                    n_cut += 1
                    punct_cnt[cls] += 1
                    conf_all.append(pmax)
                    if pmax < a.type_floor:
                        n_flag += 1
                else:
                    buf.append(ch)
            out_lines.append("".join(buf))
            if a.dump_cols:
                dumps.append({
                    "page": pi, "col": idx, "phase": phase, "cover": round(cover, 3),
                    "mode": "grid" if len(free_idx) >= 2 else "free",
                    "n_free": len(free_idx), "len": L,
                    "text": "".join(CHARSTREAM[s0:s1]),
                    "punct": "".join(buf),
                })

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.layout == "flow":
        # ---- 全局连续流：在**落点处**换行；栏边界不强制断行 ----
        #   （刻本栏是阅读单位，但「每栏一行」读起来是碎片 ⇒ 改成按句换行）
        keep_global = np.zeros(n_han, dtype=bool)
        for idx, (s0, s1, pi) in enumerate(col_spans):
            for i in range(s1 - s0):
                gi = s0 + i
                if VA[gi] and BP[gi, 1] >= a.th_low:
                    if (chain_strong[gi] and BP[gi, 1] >= a.th_low) or \
                       (chain_mid[gi] and BP[gi, 1] >= a.th_mid) or \
                       BP[gi, 1] >= a.th_high:
                        keep_global[gi] = True
        buf = []
        flow_lines = []
        # ★ 保留**文件（= 回区间）边界**：刻本每个 djvu 对应一段回次，
        #   连续流布局若丢掉边界，成品就无法分回。
        file_of_gi = [0] * n_han
        _fi = 0
        for idx, (s0, s1, pi) in enumerate(col_spans):
            v = pages[pi][0]
            for gi in range(s0, s1):
                file_of_gi[gi] = v
        cur_file = None
        for gi in range(n_han):
            fv = file_of_gi[gi]
            if cur_file is None:
                cur_file = fv
                flow_lines.append("@@FILE%d" % fv)
            elif fv != cur_file:
                if buf:
                    flow_lines.append("".join(buf))
                    buf = []
                cur_file = fv
                flow_lines.append("@@FILE%d" % fv)
            buf.append(CHARSTREAM[gi])
            if keep_global[gi]:
                # ★ 必须插入**标点**（此前 flow 分支只写字符 ⇒ 标点全丢）
                buf.append(LAB[int(TP[gi, 1:].argmax()) + 1])
                flow_lines.append("".join(buf))
                buf = []
        if buf:
            flow_lines.append("".join(buf))
        out_lines = flow_lines
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for ln in out_lines:
            f.write(ln + "\n")
    if a.dump_cols:
        with open(a.dump_cols, "w", encoding="utf-8", newline="\n") as f:
            for d in dumps:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    n_punct = sum(punct_cnt.values())
    cov_arr = np.array(cover_all) if cover_all else np.zeros(1)
    rep = {
        "spec": a.spec, "n_pages": len(pages), "n_cols": n_col, "n_han": n_han,
        "n_cuts": n_cut, "cuts_per_col": round(n_cut / max(1, n_col), 3),
        "punct_dist": {k: "%d(%.2f%%)" % (v, 100.0 * v / max(1, n_punct))
                       for k, v in punct_cnt.most_common()},
        "flagged": n_flag, "flag_pct": round(100.0 * n_flag / max(1, n_cut), 2),
        "conf_mean": round(float(np.mean(conf_all)), 4) if conf_all else -1,
        "mode": {"grid": n_grid, "free": n_free_mode},
        "phase_dist": dict(sorted(phase_cnt.items())),
        "phase_mode": a.phase_mode, "group_by": a.group_by,
        "group_phase": ([{"r0": r, "cover": round(c, 4)} for (r, c) in grp_cover]
                        if grp_cover is not None else None),
        "cover_mean": round(float(cov_arr.mean()), 4),
        "cover_ge50": round(100.0 * float((cov_arr >= 0.5).mean()), 2),
        "th_free": a.th_free, "th_cand": a.th_cand, "model": a.model,
        "mode": a.mode, "th_low": a.th_low, "th_mid": a.th_mid, "th_high": a.th_high,
        "chain_strong": int(chain_strong.sum()) if chain_strong is not None else None,
        "chain_mid": int(chain_mid.sum()) if chain_mid is not None else None,
        "out": a.out, "elapsed_s": round(time.time() - t0, 1),
    }
    rp = a.report or os.path.join(BASE, "logs", "jie_punct2_%s.json" % a.spec)
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n断句 %d（每栏 %.2f）｜标点 %s｜待核 %d（%.2f%%）"
          % (n_cut, n_cut / max(1, n_col), rep["punct_dist"], n_flag, rep["flag_pct"]))
    print("格律域 %d 栏 / 自由域 %d 栏｜相位分布 %s｜覆盖率均值 %.3f"
          % (n_grid, n_free_mode, rep["phase_dist"], rep["cover_mean"]))
    print("  -> %s\n  -> %s" % (a.out, rp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
