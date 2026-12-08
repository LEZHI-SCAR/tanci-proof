# -*- coding: utf-8 -*-
"""B-full 训练集构造：刻本字格裁图 + 对齐标签。

前提：books/yuchuanyuan_ft/ocr/ 是**已修复管线**的重跑产物（含 _cells/_x0/_x1，
字格定位可靠）。

流程：
  1) 从新产物重建识别流（含 refs: 字→(page,col,char)，_cells 可直接裁图）；
  2) 与 1987 整理本（s2t 转繁）做 4-gram+LIS 对齐 + 缝隙 difflib；
  3) 逐字打标签：
       equal 段 → 两源一致，标签 = 该字（最高可信）
       replace 段 → 标签 = 整理本侧字（s2t 归一；不在字典则弃）
       delete/insert → 弃（结构性差异）
  4) 裁字格 PNG → dataset/imgs/，写 train.txt / val.txt（95/5）；
  5) 报告 logs/ft_dataset_report.json。

用法：主环境（裁图用 numpy/PIL，无推理）
  python build_ft_dataset.py
"""
import bisect
import csv
import difflib
import glob
import json
import os
import re
from collections import Counter

import numpy as np
from PIL import Image

import opencc

BASE = os.path.dirname(os.path.abspath(__file__))
FT_OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
KB_DELIV = None            # 交付件不再用；对齐目标是 1987 整理本流
NP_TEXT = os.path.join(BASE, "work", "ycy1987_text_plain.txt")   # 简体全文
DICT_PATH = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils",
                         "ppocr_keys_v1.txt")
OUT = os.path.join(BASE, "work", "ft_dataset")

HAN = re.compile(r"[\u4e00-\u9fff]")
N = 4
ERRRUN_MAX = 8
GAP_MAX = 1500


def rebuild_stream_ft():
    chars, refs, cells_map = [], [], []
    for f in sorted(glob.glob(os.path.join(FT_OCR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        page = d["page"]
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        for ci, it in enumerate(cols):
            txt = it.get("text", "") or ""
            cells = it.get("_cells", []) or []
            if not cells:
                continue
            # glyph 序：txt 每个字符对应一个 glyph（当年管线 txt=逐 glyph
            # 识别拼接；1 glyph→1 字符为常态，多字符 glyph 会错位但占比小）
            # hanzi 的 glyph 序 = 它在 txt 中的字符位置
            if len(txt) > len(cells):
                # txt 比 cells 长 ⇒ 存在多字符 glyph，后续映射不可靠
                # 只取最后一个多字符 glyph 之前的部分？——保守整栏弃
                continue
            for m in HAN.finditer(txt):
                gi = m.start()
                if gi >= len(cells):
                    break
                chars.append(m.group(0))
                refs.append((page, ci, gi))
                cells_map.append(cells[gi])
    return "".join(chars), refs, cells_map, npages_count(FT_OCR)


def npages_count(d):
    return len(glob.glob(os.path.join(d, "p*.json")))


def uniq4_index(s):
    c = Counter(s[i:i + N] for i in range(len(s) - N + 1))
    return {g: i for i in range(len(s) - N + 1)
            for g in (s[i:i + N],) if c[g] == 1}


def lis_chain(pairs):
    pairs = sorted(pairs)
    tails, idx_of, prev = [], [], []
    for k, (_a, b) in enumerate(pairs):
        p = bisect.bisect_left(tails, b)
        if p == len(tails):
            tails.append(b)
            idx_of.append(k)
            prev.append(idx_of[p - 1] if p else -1)
        else:
            tails[p] = b
            prev.append(idx_of[p - 1] if p else -1)
            idx_of[p] = k
    out, k = [], (idx_of[-1] if idx_of else -1)
    while k != -1:
        out.append(pairs[k])
        k = prev[k]
    return out[::-1]


def longest_unequal_run(a, b):
    best = cur = 0
    for x, y in zip(a, b):
        cur = cur + 1 if x != y else 0
        best = max(best, cur)
    return best


def main():
    os.makedirs(OUT, exist_ok=True)
    img_dir = os.path.join(OUT, "imgs")
    os.makedirs(img_dir, exist_ok=True)

    rec, refs, cells_map, npages = rebuild_stream_ft()
    print("新流 %d 字（%d 页）" % (len(rec), npages))
    np_flat = HAN.sub("", "")  # placeholder
    np_flat = open(NP_TEXT, encoding="utf-8").read()
    np_han = "".join(HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    assert len(np_t) == len(np_han)
    print("整理本流 %d 字（s2t 后对齐）" % len(np_t))

    u_kb = uniq4_index(rec)
    u_np = uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = lis_chain([(u_kb[g], u_np[g]) for g in both])
    print("锚链 %d / %d = %.2f%%" % (len(chain), len(both),
                                     100.0 * len(chain) / max(1, len(both))))

    dict_chars = set(open(DICT_PATH, encoding="utf-8").read().split())
    print("字典 %d 字" % len(dict_chars))

    # 逐段 difflib 打标签
    samples = []           # (rec_pos, label)
    n_equal = n_sub = n_skip = 0
    gaps_big = 0
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        for t in range(N):
            if a1 + t < len(rec) and b1 + t < len(np_t) and \
                    rec[a1 + t] == np_t[b1 + t]:
                samples.append((a1 + t, rec[a1 + t]))
                n_equal += 1
        sd = rec[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            gaps_big += 1
            n_skip += max(len(sd), len(ss))
            continue
        sm = difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            bd, bs = sd[i1:i2], ss[j1:j2]
            if tag == "equal":
                for t, ch in enumerate(bs):
                    samples.append((a1 + N + i1 + t, ch))
                n_equal += len(bs)
            elif tag == "replace":
                L = longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
                if L > ERRRUN_MAX or (len(bd) != len(bs)
                                      and min(len(bd), len(bs)) > 6):
                    n_skip += max(len(bd), len(bs))
                    continue
                m = min(len(bd), len(bs))
                for t in range(m):
                    samples.append((a1 + N + i1 + t, bs[t]))   # 整理本侧
                    n_sub += 1
            elif tag == "delete":
                n_skip += len(bd)
            elif tag == "insert":
                n_skip += len(bs)
    head = chain[0][0] if chain else 0
    tail = len(rec) - (chain[-1][0] + N) if chain else len(rec)
    n_skip += head + tail
    print("标签候选 %d（equal %d / 纠错 %d）｜跳过 %d｜大缝 %d"
          % (len(samples), n_equal, n_sub, n_skip, gaps_big))

    # 裁图 + 过滤
    pc = {}

    def page_img(page):
        if page in pc:
            return pc[page]
        png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                           "p%05d.png" % page)
        g = np.array(Image.open(png).convert("L")) if os.path.exists(png) else None
        pc[page] = g
        return g

    train_lines, val_lines = [], []
    skipped = Counter()
    random_idx = np.random.RandomState(42)
    order = random_idx.permutation(len(samples))
    n_val = int(len(order) * 0.05)
    val_set = set(order[:n_val].tolist())

    pj_cache = {}           # 页 JSON 缓存（性能补丁：避免每 sample 重复解析同页 JSON）

    def page_json(page):
        if page not in pj_cache:
            pj_cache[page] = json.load(
                open(os.path.join(FT_OCR, "p%04d.json" % page),
                     encoding="utf-8"))
        return pj_cache[page]

    kept = 0
    for idx, (rp, label) in enumerate(samples):
        if label not in dict_chars:
            skipped["label_not_in_dict"] += 1
            continue
        page, col, ch = refs[rp]
        g = page_img(page)
        if g is None:
            skipped["no_page_img"] += 1
            continue
        d = page_json(page)
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        if col >= len(cols):
            skipped["col_oob"] += 1
            continue
        cells = cols[col].get("_cells", [])
        if ch >= len(cells):
            skipped["cell_oob"] = skipped.get("cell_oob", 0) + 1
            continue
        it = cols[col]
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
        key = ("f", page)
        if key not in pc:
            Msys = __import__("ocr_tyh_jie_mp")
            pc[key] = Msys.find_frame(g)
        frame = pc[key]
        top, bottom, _, _ = frame
        band_top = top + 29                    # 当年口径：strip[29:-24]
        aa, bb = cells[ch]                     # E-73 新语义：(y0, y1)
        y0 = band_top + aa
        y1 = band_top + bb
        if y1 - y0 < 12:
            skipped["too_small"] += 1
            continue
        crop = g[y0:y1, x0:x1]
        if crop.size == 0 or (crop < 150).mean() < 0.03:
            skipped["low_ink"] += 1
            continue
        fn = "ft_%07d.png" % kept
        Image.fromarray(crop).save(os.path.join(img_dir, fn))
        line = "imgs/%s\t%s" % (fn, label)
        (val_lines if idx in val_set else train_lines).append(line)
        kept += 1
        if kept % 50000 == 0:
            print("  已裁 %d" % kept, flush=True)

    with open(os.path.join(OUT, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines) + "\n")
    with open(os.path.join(OUT, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_lines) + "\n")
    rep = dict(rec_len=len(rec), np_len=len(np_t), chain=len(chain),
               samples=len(samples), kept=kept,
               equal=n_equal, sub=n_sub, skip=n_skip, gaps_big=gaps_big,
               skipped=dict(skipped), train=len(train_lines),
               val=len(val_lines))
    json.dump(rep, open(os.path.join(BASE, "logs", "ft_dataset_report.json"),
                        "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(" kept %d（train %d / val %d）" % (kept, len(train_lines), len(val_lines)))
    print(" skipped:", dict(skipped))
    print("-> %s" % OUT)


if __name__ == "__main__":
    main()
