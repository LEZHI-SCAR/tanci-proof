# -*- coding: utf-8 -*-
"""E-86：新书成品生产（《子虛記》《金魚緣》）—— 栏/列文本 + 模型标点 + 组装。

体例勘察结论（E-82~E-85）：
  · 《子虛記》：栏级产物（books/zixuji_ms/ocr2）**栏内已正确切字**（21~23 字/栏），
    **ord 即阅读序**、文本连贯可读 ⇒ 直接对**栏文本**做标点即可。
    （405 页栏级失败 → 用行级 fallback books/zixuji_ms/ocr_row_fb 补）
  · 《金魚緣》：只有行级产物（books/jinyuan_ms/ocr_row），**ord 序是乱的**
    （同列上下段被邻列插入）⇒ 必须先用 **cx 间隙双峰聚类**重排（E-83），
    再对重排后的列文本做标点。
    ★ 覆盖率仅 36.5%（det 跨列 + rec 只认整列前若干字）⇒ 本产出定位为**初稿**。

标点策略（沿用 E-64《天雨花》定案 + E-66 修复）：
  · **韵文域**（行长为 7 的倍数且 7~35 字）⇒ 格律位硬约束（保住七字联末）；
  · **散文域** ⇒ 自由落点；
  · 两者均加**落点最小间距 3**（按位置贪心，高置信者替换前一个）。

用法（副环境）：
  python build_ms_product2.py --spec zixuji_ms
  python build_ms_product2.py --spec jinyuan_ms
"""
import config_paths as _cfg
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

BASE = _cfg.BASE
sys.path.insert(0, BASE)
import lhm_grid_cands_text as GT  # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、"

SPECS = {
    "zixuji_ms": dict(
        title="子虛記",
        primary="ocr2", fallback="ocr_row_fb",
        out=os.path.join(_cfg.NEWBOOK, r"子虛記-機械校對版.txt"),
    ),
    "jinyuan_ms": dict(
        title="金魚緣",
        primary="ocr_row", fallback=None,
        out=os.path.join(_cfg.NEWBOOK, r"金魚緣-機械校對版.txt"),
        need_reorder=True,
    ),
}


def cluster_columns(items, w_med=None, gap_mult=0.5, gap_min=40):
    """cx 间隙双峰聚类成栏（E-83）：栏序右→左；栏内按 cy 升序。"""
    segs = sorted(items, key=lambda i: -i["cx"])
    if not segs:
        return []
    if w_med is None:
        w_med = float(np.median([i["x1"] - i["x0"] for i in segs]))
    thr = max(gap_mult * w_med, gap_min)
    cols, cur = [], [segs[0]]
    for s in segs[1:]:
        if abs(cur[-1]["cx"] - s["cx"]) <= thr:
            cur.append(s)
        else:
            cols.append(cur)
            cur = [s]
    cols.append(cur)
    out = []
    for c in cols:
        c = sorted(c, key=lambda i: i.get("cy", i.get("oy", 0)))
        txt = "".join("".join(HAN.findall(i.get("text", "") or "")) for i in c)
        if txt:
            out.append(txt)
    return out


def load_units(spec):
    """返回 [(page_id, [文本单元...])]，单元按阅读序。"""
    cfg = SPECS[spec]
    base = os.path.join(BASE, "books", spec)
    pages = {}
    for sub in (cfg["primary"], cfg["fallback"]):
        if not sub:
            continue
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
            if cfg.get("need_reorder"):
                units = cluster_columns(its)
            else:
                its = sorted(its, key=lambda x: x.get("ord", 0))
                units = []
                for it in its:
                    t = "".join(HAN.findall(it.get("text", "") or ""))
                    if t:
                        units.append(t)
            if units:
                pages.setdefault(pid, units)
    return [(p, pages[p]) for p in sorted(pages)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="zixuji_ms", choices=list(SPECS))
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
    rep_path = a.report or os.path.join(BASE, "logs", "e86_%s.json" % a.spec)

    print("载入 %s ..." % cfg["title"], flush=True)
    pages = load_units(a.spec)
    if a.limit_pages:
        pages = pages[:a.limit_pages]
    units = [u for _, us in pages for u in us]
    print("  页 %d｜单元 %d｜字 %d"
          % (len(pages), len(units), sum(len(u) for u in units)), flush=True)

    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(os.path.join(BASE, "models", "punct_bert_p10.pt"),
                    map_location="cpu")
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

    t0 = time.time()
    outs = []
    B = 200
    for c0 in range(0, len(units), B):
        grp = units[c0:c0 + B]
        chars_flat, offs = [], []
        for u in grp:
            offs.append(len(chars_flat))
            chars_flat.extend(list(u))
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, chars_flat, max_len=256, stride=224, batch=24)
        for li, u in enumerate(grp):
            base = offs[li]
            chars = list(u)
            nh = len(chars)
            verse = (7 <= nh <= 35 and nh % 7 == 0)
            cells, _n = GT.cells_of(GT.strip_punct(u))
            cands, _m = GT.candidates_text(u, min_verse_len=1)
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
                    if i in cand_han and bp[gi, 1] >= a.th_cand:
                        keep.append(i)
                else:
                    if bp[gi, 1] >= a.th_free:
                        keep.append(i)
            bpv = {i: float(bp[base + i, 1]) for i in keep}
            keep = apply_min_gap(keep, bpv, a.min_gap)
            buf = []
            for i, ch in enumerate(chars):
                gi = base + i
                if i in keep:
                    buf.append(ch)
                    buf.append(LAB[int(tp[gi, 1:].argmax()) + 1])
                else:
                    buf.append(ch)
            outs.append("".join(buf))
        if (c0 // B) % 20 == 0:
            print("  %d/%d 单元（%.0fs）" % (c0, len(units), time.time() - t0),
                  flush=True)
    print("推理完成 %.0fs" % (time.time() - t0), flush=True)

    # 组装
    lines = []
    n_han = n_pun = 0
    idx = 0
    # 卷首说明（若已生成）
    head_path = os.path.join(BASE, "work", "%s_說明.txt" % a.spec)
    if os.path.exists(head_path):
        lines.extend(open(head_path, encoding="utf-8").read().rstrip("\n").split("\n"))
        lines.append("")
    for pid, us in pages:
        lines.append("◇P%04d◇" % pid)
        for _ in us:
            o = outs[idx]
            idx += 1
            lines.append("　　" + o)
            n_han += len(HAN.findall(o))
            n_pun += sum(o.count(c) for c in PUNCT)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    dens = 100.0 * n_pun / max(1, n_han + n_pun)
    print("-> %s" % out_path)
    print("单元 %d｜汉字 %d｜标点 %d｜密度 %.2f%%" % (len(units), n_han, n_pun, dens))
    json.dump(dict(spec=a.spec, pages=len(pages), units=len(units),
                   n_han=n_han, n_punct=n_pun, density=dens,
                   th_free=a.th_free, th_cand=a.th_cand, min_gap=a.min_gap,
                   elapsed=round(time.time() - t0, 1), out=out_path),
              open(rep_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % rep_path)


if __name__ == "__main__":
    main()
