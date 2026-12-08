# -*- coding: utf-8 -*-
"""danci-atlas 数据构建：玉钏缘 MVP 页 → 站点数据。

输出（D:/Program Files (x86)/WorkBuddyAI/danci-atlas/）：
  data/yuchuanyuan/manifest.json          书目元数据
  data/yuchuanyuan/pages/pNNNN.json       每页 {chars, tokens, notes}
  data/yuchuanyuan/img/pNNNN.jpg          页图（压缩）

口径：
  - 字格坐标 = books/yuchuanyuan_ft 产物 _cells (y0,y1) + ox/rx1 + frame top+29；
  - 现代文本 = 交付件《玉釧緣-機械校對版》（简体+标点+对校）——
    新流(hanzi) ↔ 交付件流(hanzi) 4-gram+LIS+difflib 对齐，
    aligned → 交付件字（verified），未对齐 → s2t(rec字)（unverified）；
    标点：沿交付件原文索引在相邻 aligned token 之间插回；
  - 校记 = replace 段（s2t 归一后仍不同者），挂 note 到 rec 字。

用法：主环境 python build_data.py [--pages 1:18]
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
DELIV = r"D:\文稿夹\新书\玉釧緣-機械校對版.txt"
HAN = re.compile(r"[\u4e00-\u9fff]")
N = 4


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="1:16")
    ap.add_argument("--img-w", type=int, default=1500)
    a = ap.parse_args()
    p_lo, p_hi = (int(x) for x in a.pages.split(":"))

    os.makedirs(os.path.join(SITE, "data", "yuchuanyuan", "pages"), exist_ok=True)
    os.makedirs(os.path.join(SITE, "data", "yuchuanyuan", "img"), exist_ok=True)

    # ---- 1) 新流 + 交付件流 ----
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    print("新流 %d 字（%d 页）" % (len(rec), npages))
    deliv = open(DELIV, encoding="utf-8").read()
    deliv_han_pos = [m.start() for m in HAN.finditer(deliv)]
    deliv_han = "".join(deliv[i] for i in deliv_han_pos)
    print("交付件 %d 字（hanzi %d）" % (len(deliv), len(deliv_han)))

    cc = opencc.OpenCC("s2t")
    u_kb = uniq4_index(rec)
    u_np = uniq4_index(deliv_han)
    both = set(u_kb) & set(u_np)
    chain = lis_chain([(u_kb[g], u_np[g]) for g in both])
    print("锚链 %d / %d = %.2f%%" % (len(chain), len(both),
                                     100.0 * len(chain) / max(1, len(both))))

    # ---- 2) 对齐：rec_pos -> (deliv_han_pos | -1, verified) ----
    ERRRUN_MAX, GAP_MAX = BFD.ERRRUN_MAX, BFD.GAP_MAX
    amap = np.full(len(rec), -1, dtype=np.int64)
    notes = []                                   # (rec_pos, kb, np)
    n_eq = n_sub = 0
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        for t in range(N):
            if a1 + t < len(rec) and b1 + t < len(deliv_han) and \
                    rec[a1 + t] == deliv_han[b1 + t]:
                amap[a1 + t] = b1 + t
                n_eq += 1
        sd = rec[a1 + N:a2]
        ss = deliv_han[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = BFD.difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for t in range(j2 - j1):
                    amap[a1 + N + i1 + t] = b1 + N + j1 + t
                n_eq += (j2 - j1)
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
                    if cc.convert(bd[t]) != bs[t]:   # 真·字形/用字差 → 校记
                        notes.append((rp, bd[t], bs[t]))
                    n_sub += 1
    cov = int((amap >= 0).sum())
    print("映射覆盖 %d/%d = %.2f%%  replace 候选 %d" %
          (cov, len(rec), 100.0 * cov / len(rec), len(notes)))
    note_of = {rp: i for i, (rp, _, _) in enumerate(notes)}

    # ---- 3) 页级裁剪输出 ----
    # 页 → rec pos 区间（refs 已按页序）
    page_of = [r[0] for r in refs]
    pc_g, pc_f, pc_j = {}, {}, {}

    def page_ctx(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            pc_g[page] = None
            if os.path.exists(png):
                im = Image.open(png).convert("L")
                g = np.array(im)
                M.calibrate_ink(g)
                pc_g[page] = (g, M.find_frame(g))
                pj = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr",
                                  "p%04d.json" % page)
                pc_j[page] = json.load(open(pj, encoding="utf-8"))
        return pc_g[page]

    manifest_pages = []
    # rec pos → 页内序（每页独立收集其 rec pos）
    for page in range(p_lo, p_hi + 1):
        got = page_ctx(page)
        if got is None:
            print("skip p%04d（无图）" % page)
            continue
        g, frame = got
        top, bottom, _, _ = frame
        band_top = top + 29
        cols = sorted(pc_j[page].get("items", []),
                      key=lambda x: -x["ox"])

        pos_lo, pos_hi = None, None
        for i in range(len(refs) - 1, -1, -1):
            pass
        # refs 按页升序 → 用 bisect 找该页区间
        lo = bisect.bisect_left(page_of, page)
        hi = bisect.bisect_right(page_of, page)
        if hi <= lo:
            print("skip p%04d（无字符）" % page)
            continue
        pos_lo, pos_hi = lo, hi

        # 字符数组（reading order = 流序）
        chars = []
        for rp in range(pos_lo, pos_hi):
            page2, col, gi = refs[rp]
            it = cols[col] if col < len(cols) else None
            aa, bb = (cells_map[rp] if cells_map[rp] else (0, 0))
            x0 = int(it["ox"] - it["rx1"] / 2) if it else 0
            x1 = int(it["ox"] + it["rx1"] / 2) if it else 0
            y0 = band_top + aa
            y1 = band_top + bb
            if amap[rp] >= 0:
                npch = deliv_han[amap[rp]]
                st = 0
            else:
                npch = cc.convert(rec[rp])
                st = 1
            ent = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                   "ch": rec[rp], "np": npch, "v": st}
            if rp in note_of:
                ent["n"] = note_of[rp]
            chars.append(ent)

        # tokens：沿 rec 流序，aligned 之间插交付件标点
        tokens = []
        last_dh = None
        for rp in range(pos_lo, pos_hi):
            dh = int(amap[rp])
            if dh >= 0 and last_dh is not None and dh > last_dh + 1:
                # 交付件原文中两点之间可能有标点（hanzi 位置差>1）
                o_prev, o_cur = deliv_han_pos[last_dh], deliv_han_pos[dh]
                for oi in range(o_prev + 1, o_cur):
                    c = deliv[oi]
                    if not HAN.match(c):
                        tokens.append({"c": c, "r": -1})
            tokens.append({"c": chars[rp - pos_lo]["np"],
                           "r": rp,
                           "v": chars[rp - pos_lo]["v"]})
            if dh >= 0:
                last_dh = dh
        # 页尾标点（下一页首 aligned 之前的交付件尾巴）——粗略取页末 aligned
        # 后到下一个 aligned 的标点（若无下一页对齐则补一个句号逻辑交给前端）
        nxt = pos_hi
        if nxt < len(rec) and last_dh is not None:
            dh_next = int(amap[nxt])
            if dh_next > last_dh + 1:
                o_prev, o_cur = deliv_han_pos[last_dh], deliv_han_pos[dh_next]
                for oi in range(o_prev + 1, o_cur):
                    c = deliv[oi]
                    if not HAN.match(c):
                        tokens.append({"c": c, "r": -1})

        # 页图 → JPEG
        im = Image.open(os.path.join(BASE, "books", "yuchuanyuan_ft", "img",
                                     "s100", "p%05d.png" % page)).convert("RGB")
        W, H = im.size
        if W > a.img_w:
            im = im.resize((a.img_w, int(H * a.img_w / W)),
                           Image.LANCZOS)
        sx = im.size[0] / W
        sy = im.size[1] / H
        jpg = os.path.join(SITE, "data", "yuchuanyuan", "img",
                           "p%04d.jpg" % page)
        im.save(jpg, "JPEG", quality=72)
        # 坐标缩放到 JPEG 尺度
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
        manifest_pages.append({"page": page,
                               "img": pg["img"], "iw": pg["iw"], "ih": pg["ih"]})
        print("p%04d: chars %d tokens %d" % (page, len(chars), len(tokens)))

    notes_out = [{"kb": kb, "np": np} for _, kb, np in notes]
    manifest = {"book": "玉釧緣", "subtitle": "新刻玉釧緣全傳 · 道光刻本",
                "deliv": "玉釧緣-機械校對版（简体·标点·对校，未经人工终审）",
                "pages": manifest_pages, "notes": notes_out,
                "stream_len": len(rec)}
    with open(os.path.join(SITE, "data", "yuchuanyuan", "manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, separators=(",", ":"))
    print("-> %s（%d 页）" % (SITE, len(manifest_pages)))


if __name__ == "__main__":
    main()
