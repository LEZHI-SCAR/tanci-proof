# -*- coding: utf-8 -*-
"""D-② 模型裁决器 v4（定案）：新域重对齐 + CTC 强制对齐字形裁决。

与 v3 的差异（E-70~E-74 实测驱动）：
  ① **只用 v4 基线**，弃用 ft 微调模型：
     - ft 空输出率 **53%**（v4 仅 2.5%）、argmax 命中低于 v4；
     - 裁决位置 **166/170 落在 ft 训练集内**（replace 段标签就是整理本侧字）
       ⇒ ft 作「输出整理本正字」的判据 = **自证循环**（同 R2 bigram 已废弃的错误）。
     - v4 是通用预训练模型，**从未在本语料上训练** ⇒ 独立证据。
  ② 判据从「argmax 恰好等于 dc/nc」改为 **CTC 强制对齐连续分数**：
     - argmax 硬判覆盖率仅 19.5%（其余 80.5% 模型读出第三个字）；
     - 强制对齐：s(c) = 最佳 CTC 路径经过字符 c 的对数概率（O(T) DP）；
     - 实测成对判别力 **0.8285**（train 0.8426 / val 0.8398 ⇒ 无记忆效应）。
  ③ 输出**分级**：argmax 命中层（高置信）/ margin 倾向层 / 待人工层。

★ 两处实现坑（E-72 已修，勿回退）：
  - PIR 推理输出**已是 softmax 后概率**（max=1.000），不是 logits
    ⇒ 直接取 log，再套一次 softmax 会把分数压到 -300 量级、margin 恒为 0。
  - ctc_single_score 的 DP：c→c 必须隔 blank；返回值须是**走过 c 的路径**。

用法：副环境 python adjudicate_v4.py [--limit N] [--chunk 20000] [--margin 1.0]
"""
import argparse
import csv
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
from probe_e72_verdict import ctc_single_score, logsoftmax  # noqa: E402

DICT_PATH = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils",
                          "ppocr_keys_v1.txt")


def rec_logits(pred, chars, images, batch_size=48):
    """返回每张图的 raw (T, C) 概率。PIR 输出已是 softmax 后概率。"""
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
            arr = raw if raw.ndim == 3 else raw[None]
            for k, (j, _) in enumerate(sel):
                out[j] = np.asarray(arr[k], dtype=np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--margin", type=float, default=1.0,
                    help="margin 门槛：低于此值归入「待人工」")
    ap.add_argument("--out-tsv", default=os.path.join(BASE, "work",
                                                      "d_model_verdict.tsv"))
    ap.add_argument("--out-json", default=os.path.join(BASE, "work",
                                                       "d_model_verdict.json"))
    a = ap.parse_args()

    t0 = time.time()
    # ---------- 1) 新域重建 + 对齐（与训练集同口径）----------
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    print("新流 %d 字（%d 页）｜整理本流 %d 字" % (len(rec), npages, len(np_t)),
          flush=True)

    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])
    print("锚链 %d / %d = %.2f%%" % (len(chain), len(both),
                                     100.0 * len(chain) / max(1, len(both))),
          flush=True)

    N, ERRRUN_MAX, GAP_MAX = BFD.N, BFD.ERRRUN_MAX, BFD.GAP_MAX
    subs, n_equal = [], 0
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        for t in range(N):
            if a1 + t < len(rec) and b1 + t < len(np_t) and \
                    rec[a1 + t] == np_t[b1 + t]:
                n_equal += 1
        sd = rec[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = BFD.difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                n_equal += (j2 - j1)
                continue
            if tag != "replace":
                continue
            bd, bs = sd[i1:i2], ss[j1:j2]
            L = BFD.longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
            if L > ERRRUN_MAX or (len(bd) != len(bs) and min(len(bd), len(bs)) > 6):
                continue
            m = min(len(bd), len(bs))
            for t in range(m):
                subs.append((a1 + N + i1 + t, bd[t], bs[t]))
    print("replace 候选 %d（equal %d）" % (len(subs), n_equal), flush=True)

    target = [(rp, dc, nc) for rp, dc, nc in subs if cc.convert(dc) != nc]
    print("R1 后真异文候选 %d" % len(target), flush=True)
    if a.limit:
        target = target[:a.limit]

    # ---------- 2) 裁图（与训练集完全同口径）----------
    dict_chars = set(open(DICT_PATH, encoding="utf-8").read().split())
    pc_g, pc_f, pc_j = {}, {}, {}
    skipped = Counter()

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

    crops, metas = [], []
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
    print("可裁 %d（跳过 %s）｜%.0fs" % (len(crops), dict(skipped),
                                       time.time() - t0), flush=True)

    # ---------- 3) v4 推理 + 强制对齐 ----------
    pred_v4, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    print("v4 就绪｜开始推理", flush=True)

    st = Counter()
    out_rows = []
    head = ["rec_pos", "dc", "nc", "argmax", "s_dc", "s_nc", "margin",
            "best", "verdict", "level"]

    def flush_chunk(cs, ms):
        if not cs:
            return
        lgs = rec_logits(pred_v4, chars, cs)
        for (rp, dc, nc), lg in zip(ms, lgs):
            if lg is None:
                st["infer_fail"] += 1
                continue
            lp = logsoftmax(lg)
            txt = A.ctc_decode(lp.argmax(axis=1), chars)
            s_dc = ctc_single_score(lp, cls_of.get(dc, 0))
            s_nc = ctc_single_score(lp, cls_of.get(nc, 0))
            margin = s_nc - s_dc
            best = max(s_dc, s_nc)
            # 分级：argmax 命中层（高置信）> margin 倾向层 > 待人工层
            if txt == nc:
                verdict, level = "刻讹整正", "高(argmax=整理本正字)"
            elif txt == dc:
                verdict, level = "整讹刻正", "高(argmax=刻本原字)"
            elif abs(margin) >= a.margin:
                verdict = "刻讹整正" if margin > 0 else "整讹刻正"
                level = "中(margin=%.1f)" % margin
            else:
                verdict, level = "待人工", "低(margin=%.1f)" % margin
            st["n"] += 1
            st["verdict_" + verdict] += 1
            st["level_" + level.split("(")[0]] += 1
            out_rows.append([rp, dc, nc, txt, round(s_dc, 4), round(s_nc, 4),
                             round(margin, 4), round(best, 4), verdict, level])
        if st["n"] % 20000 < len(cs):
            print("  已裁决 %d" % st["n"], flush=True)

    cs, ms = [], []
    for i, (rp, dc, nc) in enumerate(metas):
        cs.append(crops[i])
        ms.append((rp, dc, nc))
        if len(cs) >= a.chunk:
            flush_chunk(cs, ms)
            cs, ms = [], []
    flush_chunk(cs, ms)

    n = max(1, st["n"])
    print("\n=== D-② v4 裁决 n=%d skip=%d ===" % (st["n"], sum(skipped.values())))
    for k in ("刻讹整正", "整讹刻正", "待人工"):
        print("  %-8s %6d（%.4f）" % (k, st["verdict_" + k], st["verdict_" + k] / n))
    for lv in ("高", "中", "低"):
        if st["level_" + lv]:
            print("  置信层 %s：%d（%.4f）" % (lv, st["level_" + lv],
                                           st["level_" + lv] / n))
    print("  skipped:", dict(skipped))

    with open(a.out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(head)
        w.writerows(out_rows)
    json.dump(dict(n=st["n"], skipped=dict(skipped),
                   verdict={k: st["verdict_" + k] for k in
                            ("刻讹整正", "整讹刻正", "待人工")},
                   levels={lv: st["level_" + lv] for lv in ("高", "中", "低")},
                   margin_gate=a.margin, model="ft_infer_v4",
                   elapsed_sec=round(time.time() - t0, 1)),
              open(a.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % a.out_tsv)


if __name__ == "__main__":
    main()
