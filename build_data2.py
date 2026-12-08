# -*- coding: utf-8 -*-
"""danci-atlas 数据构建 v2：现代文本源 = 1987 人工整理本 + p10 模型标点。

v1 教训：交付件機械校對版本身是旧 OCR 稿（早期卷垃圾多）——展示页文字质量差。
v2 改源：ycy1987_text_plain.txt（1987 黑龙江整理本 OCR，人工出版级文字），
  对齐 rec↔1987，aligned 字 = 整理本字（简体，人工质量），
  未对齐字 = s2t(rec) 兜底（标 unverified）；
  标点 = punct_bert_p10 逐页推理（模型 argmax，阈值 0.55，无标点类除外）；
  校记 = rec/1987 s2t 归一后仍不同的 replace 对。

用法（副环境，需 torch/opencc/PIL）：
  副环境python build_data2.py --pages 255:270
"""
import argparse
import bisect
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import opencc                                       # noqa: E402
import build_ft_dataset as BFD                      # noqa: E402
import ocr_tyh_jie_mp as M                          # noqa: E402

SITE = r"D:\Program Files (x86)\WorkBuddyAI\danci-atlas"
NP_TEXT = os.path.join(BASE, "work", "ycy1987_text_plain.txt")
HAN = re.compile(r"[\u4e00-\u9fff]")
N = 4
P_TH = 0.55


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


def load_punct():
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
    torch.set_num_threads(8)
    return model, tok, punct_decide.LABELS, punct_decide


def punctuate(pmodel, text):
    """text: hanzi 串 → [(idx_after_char, punct_char, prob)]"""
    model, tok, LAB, PD = pmodel
    if not text:
        return []
    tp, bp, valid = PD.char_probs_dual(model, tok, list(text),
                                       max_len=256, stride=224, batch=24)
    outs = []
    for i in range(min(len(text), tp.shape[0])):
        if not valid[i]:
            continue
        j = int(tp[i, 1:].argmax())
        p = float(tp[i, 1:].max())
        if j >= 0 and p >= P_TH:
            outs.append((i, LAB[j + 1], p))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="255:270")
    ap.add_argument("--img-w", type=int, default=1500)
    a = ap.parse_args()
    p_lo, p_hi = (int(x) for x in a.pages.split(":"))

    os.makedirs(os.path.join(SITE, "data", "yuchuanyuan", "pages"), exist_ok=True)
    os.makedirs(os.path.join(SITE, "data", "yuchuanyuan", "img"), exist_ok=True)

    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    print("新流 %d 字" % len(rec))
    np_raw = open(NP_TEXT, encoding="utf-8").read()
    np_han = "".join(HAN.findall(np_raw))
    print("1987 整理本 hanzi %d 字" % len(np_han))

    cc = opencc.OpenCC("s2t")
    u_kb = uniq4_index(rec)
    u_np = uniq4_index(np_han)
    both = set(u_kb) & set(u_np)
    chain = lis_chain([(u_kb[g], u_np[g]) for g in both])
    print("锚链 %d / %d = %.2f%%" % (len(chain), len(both),
                                     100.0 * len(chain) / max(1, len(both))))

    ERRRUN_MAX, GAP_MAX = BFD.ERRRUN_MAX, BFD.GAP_MAX
    amap = np.full(len(rec), -1, dtype=np.int64)
    notes = []
    n_sub = 0
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        for t in range(N):
            if a1 + t < len(rec) and b1 + t < len(np_han) and \
                    rec[a1 + t] == np_han[b1 + t]:
                amap[a1 + t] = b1 + t
        sd = rec[a1 + N:a2]
        ss = np_han[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = BFD.difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for t in range(j2 - j1):
                    amap[a1 + N + i1 + t] = b1 + N + j1 + t
            elif tag == "replace":
                bd, bs = sd[i1:i2], ss[j1:j2]
                L = longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
                if L > ERRRUN_MAX or (len(bd) != len(bs) and
                                      min(len(bd), len(bs)) > 6):
                    continue
                m = min(len(bd), len(bs))
                for t in range(m):
                    rp = a1 + N + i1 + t
                    amap[rp] = b1 + N + j1 + t
                    if cc.convert(bd[t]) != bs[t]:
                        notes.append((rp, bd[t], bs[t]))
                    n_sub += 1
    cov = int((amap >= 0).sum())
    print("映射覆盖 %.2f%%  校记候选 %d" % (100.0 * cov / len(rec), len(notes)))
    note_of = {rp: i for i, (rp, _, _) in enumerate(notes)}

    pmodel = load_punct()
    print("p10 标点模型就绪")

    page_of = [r[0] for r in refs]
    pc_g, pc_f, pc_j = {}, {}, {}

    def page_ctx(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            pc_g[page] = None
            if os.path.exists(png):
                g = np.array(Image.open(png).convert("L"))
                M.calibrate_ink(g)
                pc_g[page] = (g, M.find_frame(g))
                pj = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr",
                                  "p%04d.json" % page)
                pc_j[page] = json.load(open(pj, encoding="utf-8"))
        return pc_g[page]

    manifest_pages = []
    for page in range(p_lo, p_hi + 1):
        got = page_ctx(page)
        if got is None:
            continue
        g, frame = got
        top, bottom, _, _ = frame
        band_top = top + 29
        cols = sorted(pc_j[page].get("items", []), key=lambda x: -x["ox"])
        lo = bisect.bisect_left(page_of, page)
        hi = bisect.bisect_right(page_of, page)
        if hi <= lo:
            continue

        chars = []
        for rp in range(lo, hi):
            _, col, gi = refs[rp]
            it = cols[col] if col < len(cols) else None
            aa, bb = (cells_map[rp] if cells_map[rp] else (0, 0))
            x0 = int(it["ox"] - it["rx1"] / 2) if it else 0
            x1 = int(it["ox"] + it["rx1"] / 2) if it else 0
            if amap[rp] >= 0:
                npch = np_han[amap[rp]]
                st = 0
            else:
                npch = cc.convert(rec[rp])
                st = 1
            ent = {"x": x0, "y": band_top + aa, "w": x1 - x0,
                   "h": bb - aa, "ch": rec[rp], "np": npch, "v": st}
            if rp in note_of:
                ent["n"] = note_of[rp]
            chars.append(ent)

        tokens = [{"c": c["np"], "r": lo + i, "v": c["v"]}
                  for i, c in enumerate(chars)]
        # p10 标点：对页内 modern hanzi 串推理
        han_str = "".join(c["np"] for c in chars)
        for idx, pch, _p in punctuate(pmodel, han_str):
            j = idx + 1
            if j < len(tokens):
                tokens.insert(j, {"c": pch, "r": -1})
        # 段内长串按句号分组（前端朗读用）——存 sentence 边界即可

        im = Image.open(os.path.join(BASE, "books", "yuchuanyuan_ft", "img",
                                     "s100", "p%05d.png" % page)).convert("RGB")
        W, H = im.size
        if W > a.img_w:
            im = im.resize((a.img_w, int(H * a.img_w / W)), Image.LANCZOS)
        sx, sy = im.size[0] / W, im.size[1] / H
        im.save(os.path.join(SITE, "data", "yuchuanyuan", "img",
                             "p%04d.jpg" % page), "JPEG", quality=72)
        for c in chars:
            c["x"] = round(c["x"] * sx)
            c["y"] = round(c["y"] * sy)
            c["w"] = max(1, round(c["w"] * sx))
            c["h"] = max(1, round(c["h"] * sy))

        pg = {"page": page, "img": "img/p%04d.jpg" % page,
              "iw": im.size[0], "ih": im.size[1],
              "chars": chars, "tokens": tokens}
        with open(os.path.join(SITE, "data", "yuchuanyuan", "pages",
                               "p%04d.json" % page), "w",
                  encoding="utf-8") as f:
            json.dump(pg, f, ensure_ascii=False, separators=(",", ":"))
        manifest_pages.append({"page": page, "img": pg["img"],
                               "iw": pg["iw"], "ih": pg["ih"]})
        vr = sum(1 for c in chars if c["v"] == 0) / max(1, len(chars))
        print("p%04d: chars %d  整理本覆盖 %.2f  tokens %d"
              % (page, len(chars), vr, len(tokens)))

    manifest = {
        "book": "玉釧緣", "subtitle": "新刻玉釧緣全傳 · 道光刻本",
        "modern": "現代閱讀版：1987 黑龍江整理本（人工文字）+ p10 模型標點",
        "pages": manifest_pages,
        "notes": [{"kb": kb, "np": np} for _, kb, np in notes],
        "stream_len": len(rec),
    }
    with open(os.path.join(SITE, "data", "yuchuanyuan", "manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, separators=(",", ":"))
    print("-> SITE 完成（%d 页）" % len(manifest_pages))


if __name__ == "__main__":
    main()
