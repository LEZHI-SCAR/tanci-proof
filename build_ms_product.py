# -*- coding: utf-8 -*-
"""E-82：《金魚緣》《子虛記》成品生产（行级标点 + 组装）。

背景（2026-11-23 接手后勘察）：
  · 两本是**竖排手写对开本**，行级 OCR 已完成（金魚緣 583 页 / 子虛記 4,013 页）；
  · 现有 `work/*_ms_text.txt` 把**一页的所有行拼成一行**（125~214 字）
    ⇒ **行边界丢失**，无法逐行标点；
  · 行级 items 保留**阅读序**（`ord` 已排序）⇒ 可直接按序取行，无需重建版面。
  · 版式：每行 5~15 字（折行），韵文与散文混排 ⇒ 体裁分流必要
    （与《天雨花》同类问题，E-64 已验证「按行长/域分流」有效）。

流程：
  1) 读行级 OCR JSON（`books/<spec>/ocr_row/` 或 `ocr_row_fb/`），
     取 items 按 ord 排序 → 一行一条；
  2) **行级标点**：复用 E-60 的「格律候选 + 模型 argmax」管线
     （`build_lhm_v98_punct_cands.py --text` 模式）+ 体裁分流
     （韵文行：行长为 7 的倍数且 7~35 字 ⇒ 格律位硬约束；
       散文行：自由落点 + 最小间距 3）；
  3) 组装成品：回���行边界（每行独立成段），保留 `◇P0001◇` 页标记，
     输出《<书名>-機械校對版.txt》。

用法：
  副环境 python build_ms_product.py --spec jinyuan_ms --limit-pages 20
  副环境 python build_ms_product.py --spec jinyuan_ms            # 全量
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import lhm_grid_cands_text as GT  # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、"

SPECS = {
    "jinyuan_ms": dict(
        title="金魚緣",
        rows=["ocr_row", "ocr_row_fb"],
        out="D:/文稿夹/新书/金魚緣-機械校對版.txt",
    ),
    "zixuji_ms": dict(
        title="子虛記",
        rows=["ocr_row", "ocr_row_fb"],
        out="D:/文稿夹/新书/子虛記-機械校對版.txt",
    ),
}


def load_rows(spec):
    """返回 [(page_id, 行文本)]，按 ord 排序；栏级优先、缺则行级 fallback。"""
    cfg = SPECS[spec]
    base = os.path.join(BASE, "books", spec)
    pages = {}
    for sub in cfg["rows"]:
        d = os.path.join(base, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            pid = int(re.findall(r"p(\d+)", fn)[0])
            try:
                data = json.load(open(os.path.join(d, fn), encoding="utf-8"))
            except Exception:
                continue
            its = data.get("items", []) or []
            if not its:
                continue
            its = sorted(its, key=lambda x: x.get("ord", 0))
            texts = []
            for it in its:
                t = "".join(HAN.findall(it.get("text", "") or ""))
                if t:
                    texts.append(t)
            if texts:
                pages.setdefault(pid, texts)
    return [(p, pages[p]) for p in sorted(pages)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="jinyuan_ms", choices=list(SPECS))
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--th-free", type=float, default=0.50)
    ap.add_argument("--th-cand", type=float, default=0.10)
    ap.add_argument("--min-gap", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    cfg = SPECS[a.spec]
    out_path = a.out or cfg["out"]
    rep_path = a.report or os.path.join(BASE, "logs", "e82_%s.json" % a.spec)

    print("载入行级 OCR...", flush=True)
    pages = load_rows(a.spec)
    if a.limit_pages:
        pages = pages[:a.limit_pages]
    print("  页 %d｜行 %d"
          % (len(pages), sum(len(v) for _, v in pages)), flush=True)

    # ---------- 模型加载（沿用 E-60 口径）----------
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(os.path.join(BASE, "models", "punct_bert_p10.pt"), map_location="cpu")
    if isinstance(sd, dict):
        for k in ("state", "model_state", "model"):
            if k in sd:
                sd = sd[k]
                break
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(a.threads)
    LAB = punct_decide.LABELS
    print("模型就绪", flush=True)

    # ---------- 行级标点（体裁分流）----------
    def apply_min_gap(keep, bpv, min_gap):
        """按位置贪心扫描；间距不足时高置信者替换前一个（E-66 修复）。"""
        if not keep or min_gap <= 0:
            return sorted(keep)
        out = []
        for k in sorted(keep):
            if out and (k - out[-1]) < min_gap:
                if bpv[k] > bpv[out[-1]]:
                    out[-1] = k
                continue
            out.append(k)
        return out

    flat = []
    line_of = []
    for pi, (pid, rows) in enumerate(pages):
        for ri, ln in enumerate(rows):
            flat.append(ln)
            line_of.append((pi, ri))

    t0 = time.time()
    print("推理 %d 行...", flush=True)
    outs = []
    B = 200
    for c0 in range(0, len(flat), B):
        grp = flat[c0:c0 + B]
        chars_flat = []
        offs = []
        for ln in grp:
            offs.append(len(chars_flat))
            chars_flat.extend(list(ln))
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, chars_flat, max_len=256, stride=224, batch=24)
        for li, ln in enumerate(grp):
            base = offs[li]
            chars = list(ln)
            nh = len(chars)
            verse = (7 <= nh <= 35 and nh % 7 == 0)
            cells, _n = GT.cells_of(GT.strip_punct(ln))
            cands, _m = GT.candidates_text(ln, min_verse_len=1)
            cand_han = set()
            for ci in cands:
                hi = GT.to_han_index(cells, ci)
                if hi >= 0:
                    cand_han.add(hi)
            keep = []
            for i in range(nh):
                gi = base + i
                if not valid[gi]:
                    continue
                if verse:
                    # 韵文域：格律位硬约束（保住七字联末）
                    if i in cand_han and bp[gi, 1] >= a.th_cand:
                        keep.append(i)
                else:
                    # 散文域：自由落点
                    if bp[gi, 1] >= a.th_free:
                        keep.append(i)
            bpv = {i: float(bp[base + i, 1]) for i in keep}
            keep = apply_min_gap(keep, bpv, a.min_gap)
            buf = []
            for i, ch in enumerate(chars):
                gi = base + i
                if i in keep:
                    cls = LAB[int(tp[gi, 1:].argmax()) + 1]
                    buf.append(ch)
                    buf.append(cls)
                else:
                    buf.append(ch)
            outs.append("".join(buf))
        if (c0 // B) % 20 == 0:
            print("  %d/%d 行（%.0fs）" % (c0, len(flat), time.time() - t0),
                  flush=True)
    print("推理完成 %.0fs" % (time.time() - t0), flush=True)

    # ---------- 组装 ----------
    idx = 0
    lines = []
    n_han = n_pun = 0
    for pi, (pid, rows) in enumerate(pages):
        lines.append("◇P%04d◇" % pid)
        for ri in range(len(rows)):
            o = outs[idx]
            idx += 1
            lines.append("　　" + o)
            n_han += len(HAN.findall(o))
            n_pun += sum(o.count(c) for c in PUNCT)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    dens = 100.0 * n_pun / max(1, n_han + n_pun)
    print("-> %s" % out_path, flush=True)
    print("行 %d｜汉字 %d｜标点 %d｜密度 %.2f%%"
          % (len(flat), n_han, n_pun, dens), flush=True)
    json.dump(dict(spec=a.spec, pages=len(pages), lines=len(flat),
                   n_han=n_han, n_punct=n_pun, density=dens,
                   th_free=a.th_free, th_cand=a.th_cand, min_gap=a.min_gap,
                   elapsed=round(time.time() - t0, 1), out=out_path),
              open(rep_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % rep_path)


if __name__ == "__main__":
    main()
