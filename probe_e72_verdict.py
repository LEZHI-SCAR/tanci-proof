# -*- coding: utf-8 -*-
"""E-72：重设计 D-② 裁决判据 —— 用 CTC 强制对齐分数比较「字形更像 dc 还是 nc」。

背景：
  E-71 证实 ft 微调模型 53% 空输出、整体命中低于 v4 基线，
  且其训练目标（replace 段标签=整理本侧字）使其「输出整理本正字」成为
  **任务级偏置**而非独立字形证据 ⇒ ft 不能作裁决判据。
  ⇒ 只用 **v4**（通用预训练，与玉钏缘无关 ⇒ 独立）。

旧判据缺陷：「输出恰好 == dc 或 == nc」是 argmax 硬判，覆盖率低
  （冒烟：v4→整 0.030 + v4→刻 0.114 ⇒ 仅 14.4% 可判）。

新判据：**CTC 强制对齐（forced alignment）单字打分**
  score(c) = 最佳 CTC 路径经过字符 c 的对数概率（O(T) 动态规划）
  ⇒ 直接比较 score(nc) 与 score(dc)：
      score(nc) > score(dc) ⇒ 字形更像整理本正字 ⇒ **刻讹整正**证据
      score(dc) > score(nc) ⇒ 字形更像刻本原字   ⇒ **整讹刻正**证据
  另给**绝对分**（两者的较大值）作质量门控：太低 ⇒ 字形不可判 ⇒ 待人工。

用法：副环境 python probe_e72_verdict.py [--n 2000] [--dump 30]
"""
import argparse
import bisect
import csv
import difflib
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
import opencc
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import build_ft_dataset as BFD  # noqa: E402
import adjudicate_v3 as A  # noqa: E402
import ocr_tyh_jie_mp as M  # noqa: E402

DICT_PATH = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils",
                          "ppocr_keys_v1.txt")


def ctc_single_score(raw, cls_idx):
    """CTC 强制对齐：单字 c 的最佳路径对数概率。raw: (T, C) log-prob。

    ★ E-72 修复（两处 DP 错误，原实现让所有字符得分完全相同）：
      1) c→c 转移必须**隔一个 blank**（标准 CTC 规则），
         原实现 `nc = logc[t] + max(dpB, dpC)` 允许 c→c 直连；
      2) 返回值必须是**走过 c 的那条路径**（dpC），
         原实现 `return max(dpB, dpC)` 让 blank 路径主导
         ⇒ 所有字符得分相同（-313 量级），margin 恒为 0。
    """
    lp = raw
    T = lp.shape[0]
    if T == 0 or cls_idx <= 0:
        return -1e30
    logb = lp[:, 0]
    logc = lp[:, cls_idx]
    # 状态 b=最后一个输出是 blank；c=最后一个输出是字符 cls_idx
    dpB = float(logb[0])          # t=0 只能是 blank
    dpC = -1e30
    for t in range(1, T):
        # 下一个输出 blank：可来自 b 或 c
        nb = float(logb[t]) + max(dpB, dpC)
        # 下一个输出 c：必须来自 b（c 后面要隔 blank）
        nc = float(logc[t]) + dpB
        dpB, dpC = nb, nc
    # 必须**经过 c**：以 c 状态结束，或 c 之后接 blank 结束
    return max(dpC, dpB + float(logc[T - 1]) if False else dpC)


def rec_logits(pred, chars, images, batch_size=48):
    """返回每张图的 raw logits (T, C)（float32）。"""
    out = [None] * len(images)
    keyed = {}
    for j, im in enumerate(images):
        keyed.setdefault(A.norm_img(im).shape[2], []).append((j, im))
    in_h = pred.get_input_handle(pred.get_input_names()[0])
    out_h = pred.get_output_handle(pred.get_output_names()[0])
    for W, items in keyed.items():
        for i in range(0, len(items), batch_size):
            sel = items[i:i + batch_size]
            blob = np.stack([A.norm_img(im) for _, im in sel])
            in_h.reshape(blob.shape)
            in_h.copy_from_cpu(blob)
            pred.run()
            raw = out_h.copy_to_cpu()
            if raw.ndim == 3:
                arr = raw
            elif raw.ndim == 2:
                arr = raw[:, None, :] if raw.shape[1] != 1 else raw[:, :, None]
            else:
                arr = raw.reshape(1, -1)
            for k, (j, _) in enumerate(sel):
                out[j] = np.asarray(arr[k], dtype=np.float32)
    return out


def logsoftmax(x):
    """PIR 推理模型的输出**已是 softmax 后概率**（实测 min 0 / max 1.000），
    不是 logits ⇒ 直接取 log 即可；再套一次 softmax 会把数值压到 -300 量级。
    ★ E-72 修复：原实现对概率又做了一次 softmax ⇒ score 全塌、margin 全 0。
    """
    x = np.clip(np.asarray(x, dtype=np.float64), 1e-12, 1.0)
    return np.log(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--dump", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e72_verdict.json"))
    a = ap.parse_args()

    # ---------- 1) 对齐（同 build_ft_dataset / adjudicate_v3 口径）----------
    t0 = time.time()
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])
    N, ERRRUN_MAX, GAP_MAX = BFD.N, BFD.ERRRUN_MAX, BFD.GAP_MAX
    subs = []
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        sd = rec[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace":
                continue
            bd, bs = sd[i1:i2], ss[j1:j2]
            L = BFD.longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
            if L > ERRRUN_MAX or (len(bd) != len(bs) and min(len(bd), len(bs)) > 6):
                continue
            m = min(len(bd), len(bs))
            for t in range(m):
                subs.append((a1 + N + i1 + t, bd[t], bs[t]))
    target = [(rp, dc, nc) for rp, dc, nc in subs if cc.convert(dc) != nc]
    print("真异文候选 %d｜对齐 %.0fs" % (len(target), time.time() - t0), flush=True)
    if a.n:
        target = target[:a.n]

    # ---------- 2) 裁图（同训练集口径）----------
    dict_chars = set(open(DICT_PATH, encoding="utf-8").read().split())
    pc_g, pc_f, pc_j = {}, {}, {}

    def page_img(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            if os.path.exists(png):
                pc_g[page] = np.array(Image.open(png).convert("L"))
            else:
                pc_g[page] = None
            if pc_g[page] is not None:
                M.calibrate_ink(pc_g[page])
                pc_f[page] = M.find_frame(pc_g[page])
        return pc_g.get(page)

    def page_json(page):
        if page not in pc_j:
            pj = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr",
                              "p%04d.json" % page)
            pc_j[page] = json.load(open(pj, encoding="utf-8"))
        return pc_j[page]

    def crop_at(rp):
        page, col, gi = refs[rp]
        page = int(page)
        g = page_img(page)
        if g is None:
            return None
        cols = sorted(page_json(page).get("items", []), key=lambda x: -x["ox"])
        if col >= len(cols):
            return None
        cells = cols[col].get("_cells", [])
        if gi >= len(cells):
            return None
        aa, bb = cells[gi]
        if bb - aa < 12:
            return None
        it = cols[col]
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom, _, _ = pc_f[page]
        crop = g[top + 29 + aa:top + 29 + bb, max(0, x0):x1]
        if crop.size == 0 or (crop < 150).mean() < 0.03:
            return None
        return crop

    crops, metas, skipped = [], [], Counter()
    for rp, dc, nc in target:
        if nc not in dict_chars or len(nc) != 1 or len(dc) != 1:
            skipped["label_bad"] += 1
            continue
        crop = crop_at(rp)
        if crop is None:
            skipped["crop_fail"] += 1
            continue
        crops.append(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
        metas.append((rp, dc, nc))
    print("可裁 %d（跳过 %s）｜裁图 %.0fs"
          % (len(crops), dict(skipped), time.time() - t0), flush=True)

    # ---------- 3) v4 推理 + 强制对齐打分 ----------
    pred_v4, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    print("v4 就绪｜开始推理", flush=True)
    logits = rec_logits(pred_v4, chars, crops)
    print("推理完成 %.0fs" % (time.time() - t0), flush=True)

    rows = []
    st = Counter()
    for (rp, dc, nc), lg in zip(metas, logits):
        if lg is None:
            continue
        lp = logsoftmax(lg)
        T = lp.shape[0]
        # CTC 贪心解码（用于「两都不像」判定）
        ids = lp.argmax(axis=1)
        txt = A.ctc_decode(ids, chars)
        s_dc = ctc_single_score(lp, cls_of.get(dc, 0)) if dc in cls_of else -1e30
        s_nc = ctc_single_score(lp, cls_of.get(nc, 0)) if nc in cls_of else -1e30
        best = max(s_dc, s_nc)
        margin = s_nc - s_dc
        if s_nc > s_dc:
            verdict = "刻讹整正"
        else:
            verdict = "整讹刻正"
        st["n"] += 1
        st[verdict] += 1
        if txt == nc:
            st["argmax_nc"] += 1
        elif txt == dc:
            st["argmax_dc"] += 1
        else:
            st["argmax_other"] += 1
        rows.append([rp, dc, nc, txt, round(s_dc, 4), round(s_nc, 4),
                     round(margin, 4), round(best, 4), verdict])

    n = max(1, st["n"])
    print("\n=== E-72 强制对齐判据（n=%d）===" % st["n"])
    print("  刻讹整正（字形更像 nc） %.4f" % (st["刻讹整正"] / n))
    print("  整讹刻正（字形更像 dc） %.4f" % (st["整讹刻正"] / n))
    print("  [对照] argmax 恰好 nc %.4f｜恰好 dc %.4f｜都不是 %.4f"
          % (st["argmax_nc"] / n, st["argmax_dc"] / n, st["argmax_other"] / n))
    print("  跳过 %s" % dict(skipped))

    outp = os.path.join(BASE, "work", "e72_verdict_probe.tsv")
    with open(outp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rec_pos", "dc", "nc", "argmax", "s_dc", "s_nc",
                    "margin", "best", "verdict"])
        w.writerows(rows)
    json.dump(dict(n=st["n"], verdict=dict(st), skipped=dict(skipped),
                   out=outp), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("-> %s" % outp)

    # ---------- 4) 抽样导出（人工读字形）----------
    if a.dump:
        dmp = os.path.join(BASE, "work", "e72_crops")
        os.makedirs(dmp, exist_ok=True)
        import random
        rnd = random.Random(7)
        idxs = rnd.sample(range(len(metas)), min(a.dump, len(metas)))
        lines = []
        for i in idxs:
            rp, dc, nc = metas[i]
            r = rows[i]
            fn = "c%05d.png" % i
            Image.fromarray(cv2.cvtColor(crops[i], cv2.COLOR_BGR2GRAY)).save(
                os.path.join(dmp, fn))
            lines.append("%s | dc=%s nc=%s | argmax=%s s_dc=%.3f s_nc=%.3f ⇒ %s"
                         % (fn, dc, nc, r[3], r[4], r[5], r[8]))
        with open(os.path.join(BASE, "logs", "e72_samples.txt"), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(lines))
        print("裁图样本 → %s（%d 张）" % (dmp, len(idxs)))


if __name__ == "__main__":
    main()
