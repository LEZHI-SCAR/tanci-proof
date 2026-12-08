# -*- coding: utf-8 -*-
"""刻本标点**离线对照实验**：概率落盘 → 扫描阈值/模式/相位策略。

用途
----
《再造天》《玉钏缘》刻本上，格律硬约束是否成立？先落盘一次模型概率，
再离线比较：
  * 自由断句（阈值扫描）
  * 格律硬约束（相位：逐栏 / 全局累计）
  * 格律 + 韵脚（可选）
并输出每栏的可读样本供人工判读。

用法
----
  "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \\
      probe_jie_punct_grid.py --spec zaizaotian_dg --limit-pages 60 \\
      --npz work/jie_probe_zaizt.npz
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
HAN = __import__("re").compile(r"[\u4e00-\u9fff]")


def grid_ends(L, phase):
    out = []
    p = phase + 6
    while p < L:
        out.append(p)
        p += STEP
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--work", default=os.path.join(BASE, "books"))
    ap.add_argument("--limit-pages", type=int, default=60)
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--page-block", type=int, default=40)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--samples", default=None)
    a = ap.parse_args()

    t0 = time.time()
    pages = load_columns(a.spec, a.work)
    if a.limit_pages:
        pages = pages[:a.limit_pages]
    n_han = sum(len(x) for _v, _g, c in pages for x in c)
    print("页 %d / 栏 %d / 字 %d" % (len(pages), sum(len(c) for _v, _g, c in pages), n_han))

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
    LAB = punct_decide.LABELS
    print("模型就绪（%.0fs）" % (time.time() - t0))

    TP = np.zeros((n_han, 5), dtype=np.float32)
    BP = np.zeros((n_han, 2), dtype=np.float32)
    VA = np.zeros(n_han, dtype=bool)
    CHAR = []
    spans = []
    gpos = 0
    B = max(1, a.page_block)
    for b0 in range(0, len(pages), B):
        grp = pages[b0:b0 + B]
        flat = []
        sp = []
        for pi, (vol, g, cols) in enumerate(grp):
            for ci, c in enumerate(cols):
                sp.append((len(flat), len(flat) + len(c), b0 + pi, ci))
                flat.extend(c)
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, flat, max_len=256, stride=224, batch=24)
        blk = gpos
        TP[gpos:gpos + len(flat)] = tp
        BP[gpos:gpos + len(flat)] = bp
        VA[gpos:gpos + len(flat)] = valid
        CHAR.extend(flat)
        for (s0, s1, pi, ci) in sp:
            spans.append((blk + s0, blk + s1, pi, ci))
        gpos = blk + len(flat)
        print("  %d/%d 页（%.0fs）" % (min(b0 + B, len(pages)), len(pages), time.time() - t0),
              flush=True)

    np.savez_compressed(a.npz, tp=TP, bp=BP, valid=VA,
                        chars=np.array("".join(CHAR)),
                        spans=np.array(spans, dtype=np.int64))
    print("概率已落盘：%s（%d 字，%.0fs）" % (a.npz, gpos, time.time() - t0))

    # ---------- 离线对照 ----------
    z = np.load(a.npz, allow_pickle=True)
    TP, BP, VA = z["tp"], z["bp"], z["valid"]
    SP = z["spans"]
    ncol = len(SP)
    print("\n═══ ① 边界概率分布（刻本上的模型置信）═══")
    b1 = BP[:, 1]
    for th in (0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1):
        print("   bp≥%.1f 的字符：%d（%.2f%%）" % (th, int((b1 >= th).sum()),
                                                  100.0 * float((b1 >= th).mean())))
    print("   bp 均值 %.4f｜中位 %.4f" % (float(b1.mean()), float(np.median(b1))))

    print("\n═══ ② 自由断句：每栏断点数（阈值扫描）═══")
    for th in (0.8, 0.6, 0.5, 0.4, 0.3, 0.2):
        cnt = []
        for (s0, s1, pi, ci) in SP:
            n = sum(1 for i in range(s1 - s0) if VA[s0 + i] and BP[s0 + i, 1] >= th)
            cnt.append(n)
        cnt = np.array(cnt)
        print("   th=%.1f：每栏断点 均值 %.2f 中位 %.1f｜0 点的栏 %d（%.1f%%）"
              % (th, cnt.mean(), np.median(cnt), int((cnt == 0).sum()),
                 100.0 * float((cnt == 0).mean())))

    print("\n═══ ③ 格律一致性：自由落点落在「7 的倍数位」的比率 ═══")
    for th in (0.8, 0.5, 0.3, 0.2):
        tot = 0
        best_hit = 0
        for r0 in range(STEP):
            hit = 0
            for (s0, s1, pi, ci) in SP:
                for i in range(s1 - s0):
                    if VA[s0 + i] and BP[s0 + i, 1] >= th:
                        tot += 1
                        if (i - r0) % STEP == 6:
                            hit += 1
            best_hit = max(best_hit, hit)
        print("   th=%.1f：落点 %d｜最优相位命中率 %.4f"
              % (th, tot // STEP, best_hit / max(1, tot)))

    print("\n═══ ④ 栏长 vs 7 的倍数（版式自洽性）═══")
    lens = np.array([s1 - s0 for (s0, s1, pi, ci) in SP])
    print("   栏长中位 %.0f｜7 倍数栏 %.1f%%｜均值 %.1f"
          % (np.median(lens), 100.0 * float((lens % 7 == 0).mean()), lens.mean()))
    # 连续流的累计长度在 7 的倍数上的分布（若栏是连续韵文 ⇒ 累计长度应近似 7 倍数）
    cum = 0
    rem = collections.Counter()
    for (s0, s1, pi, ci) in SP:
        cum += (s1 - s0)
        rem[cum % 7] += 1
    print("   累计长度 mod 7 分布：%s" % dict(sorted(rem.items())))

    if a.samples:
        with open(a.samples, "w", encoding="utf-8", newline="\n") as f:
            for (s0, s1, pi, ci) in SP:
                txt = "".join(CHAR[s0:s1])
                if len(txt) < 10:
                    continue
                f.write("p%d c%d L%d | %s\n" % (pi, ci, s1 - s0, txt))
    print("样本已写出：%s" % a.samples)


if __name__ == "__main__":
    main()
