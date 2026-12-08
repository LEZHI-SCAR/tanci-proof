# -*- coding: utf-8 -*-
"""B' 探针②-final：栏级重识别 + 文本对齐定位字形 + 双 rec 模型对比。

为什么不再用 cells[ch] 直接定位：
  当年 pitch_ref 投票用的是剔杂前的全部栏（产物 JSON 只有剔后栏），
  无法精确复现 ⇒ split_cells 相位漂移 ⇒ 字格索引错位（一致性实测仅 10%）。
  改为：对目标栏重跑 recognize_column（当年管线）→ 新 txt 与当年 text
  SequenceMatcher 对齐 → kb 位置对应字符的当年 text 序 → 映射到新 txt 序
  → 对应 glyph（new_txt 与 glyph 1:1）→ 裁图 → 双模型识别。

输出：work/b2_dual_vote_result.json
"""
import argparse
import csv
import difflib
import json
import os
import random
import re
import sys

import cv2
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import ocr_tyh_jie_mp as M          # noqa: E402
import jie_grid as JG               # noqa: E402
HAN = re.compile(r"[\u4e00-\u9fff]")


def make_rec_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    raw = dict(s.get_modelmeta().custom_metadata_map).get("character")
    cl = ["blank"] + raw.splitlines() + [" "]
    return s, cl, s.get_inputs()[0].name


def rec_batch(session, cl, inp, images, batch_size=16):
    results = [("", 0.0)] * len(images)
    ratios = [im.shape[1] / float(im.shape[0]) for im in images]
    order = np.argsort(np.array(ratios))
    H48 = 48
    for i in range(0, len(order), batch_size):
        sel = order[i:i + batch_size]
        max_ratio = max(ratios[j] for j in sel)
        W = int(H48 * max_ratio)
        batch = np.zeros((len(sel), 3, H48, W), dtype=np.float32)
        for k, j in enumerate(sel):
            im = images[j]
            h, w = im.shape[:2]
            nw = max(1, min(W, int(round(H48 * w / float(h)))))
            rs = cv2.resize(im, (nw, H48)).astype(np.float32)
            batch[k, :, :, :nw] = rs.transpose(2, 0, 1) / 255.0
            if nw < W:
                batch[k, :, :, nw:] = 1.0
        out = session.run(None, {inp: batch})[0].argmax(axis=2)
        for k, j in enumerate(sel):
            chars, last = [], -1
            for idx in out[k]:
                if idx != last and 0 < idx < len(cl):
                    chars.append(cl[idx])
                last = idx
            results[j] = ("".join(chars).strip(), 0.0)
    return results


class ColRec:
    """页缓存 + 目标栏重识别（当年管线）→ 对齐定位。"""

    def __init__(self):
        self.pc = {}

    def get(self, page):
        if page in self.pc:
            return self.pc[page]
        pj = os.path.join(BASE, "books", "yuchuanyuan", "ocr",
                          "p%04d.json" % page)
        png = os.path.join(BASE, "books", "yuchuanyuan", "img", "s100",
                           "p%05d.png" % page)
        if not (os.path.exists(pj) and os.path.exists(png)):
            self.pc[page] = None
            return None
        dd = json.load(open(pj, encoding="utf-8"))
        cols = sorted(dd.get("items", []), key=lambda x: -x["ox"])
        g = np.array(Image.open(png).convert("L"))
        M.calibrate_ink(g)
        frame = M.find_frame(g)
        self.pc[page] = (g, frame, cols)
        return self.pc[page]

    def locate(self, page, col, char_han_idx):
        """返回 (glyph 灰度图, 当年字符, 新识别字符) 或 None。

        char_han_idx：当年 text 中第 char_han_idx 个 hanzi（HAN 序）。
        """
        got = self.get(page)
        if got is None:
            return None
        g, frame, cols = got
        if col < 0 or col >= len(cols):
            return None
        it = cols[col]
        old_text = it.get("text", "") or ""
        han_pos = [m for m in HAN.finditer(old_text)]
        if char_han_idx >= len(han_pos):
            return None
        kb_char = han_pos[char_han_idx].group(0)
        # 栏条（当年口径）
        cx0 = int(it["ox"] - it["rx1"] / 2)
        cx1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom, _, _ = frame
        strip = g[max(0, top):bottom + 1, max(0, cx0):cx1]
        if strip.size == 0:
            return None
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s.size == 0:
            return None
        txt_new, nch, sc, cellinfo = M.recognize_column(
            s, want_cells=True, cell_min=None, acf_lo=None)
        if not txt_new:
            return None
        # 当年 text 与新 txt 对齐：需要把当年 text 与 new 都转成"字符序列"
        # 当年 text 的 hanzi 在 text 中的位置序列
        text_pos_of_han = [m.start() for m in han_pos]
        sm = difflib.SequenceMatcher(None, old_text, txt_new, autojunk=False)
        # 老第 char_han_idx 个 hanzi 在 old_text 的 pos
        pos_old = text_pos_of_han[char_han_idx]
        # 映射 pos_old -> txt_new 位置
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if i1 <= pos_old < i2:
                if tag == "equal":
                    j = j1 + (pos_old - i1)
                    if j < nch and j < len(cellinfo):
                        hh, _ink = cellinfo[j]
                        # cellinfo 只给 (h, ink_rows)，无 y 起点——
                        # 用 split_cells 对齐：重跑 split_cells 与 glyphs 一致性
                        # （recognize_column 内部 cells→glyphs 过滤后顺序一致，
                        #   cellinfo[j] 对应第 j 个 glyph；但 y 区间需重算）
                        cells = JG.split_cells(
                            s, pitch_ref=None)  # 相位可能漂移，仅取数量参考
                        # 回退：在 s 上按 glyph 定位不可靠 ⇒ 用近似中心
                        # 以 cellinfo[j] 高度从 cells 里找第 j 个**未被过滤**的格
                        keep = []
                        for aa, bb in cells:
                            c = JG.crop_glyph(s[aa:bb, :])
                            if c is None or c.shape[0] < 12 or c.shape[1] < 6:
                                continue
                            keep.append((aa, bb))
                        if j < len(keep):
                            aa, bb = keep[j]
                            pad = max(2, (bb - aa) // 10)
                            return (s[max(0, aa - pad):bb + pad, :],
                                    kb_char, txt_new[j] if j < len(txt_new) else "")
                return None
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from PIL import Image  # noqa

    s_v4, cl_v4, in_v4 = make_rec_session(
        os.path.join(BASE, "models", "ch_PP-OCRv4_rec_infer.onnx"))
    s_cht, cl_cht, in_cht = make_rec_session(
        os.path.join(BASE, "models", "chinese_cht_PP-OCRv3_rec_infer.onnx"))
    import opencc
    cc = opencc.OpenCC("t2s")

    dnp = np.load(os.path.join(BASE, "work", "kbpos_map.npz"))
    mapping, refs = dnp["mapping"], dnp["refs"]

    rows = []
    with open(os.path.join(BASE, "work", "ycy1987_dual_yiwen_detail.tsv"),
              encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for row in r:
            if row[1] == "sub" and len(row[3]) == 1 and len(row[4]) == 1:
                rows.append((int(row[2]), row[3], row[4]))
    random.seed(a.seed)
    random.shuffle(rows)

    cr = ColRec()
    # ---- 一致性部分：随机非异文位置，v4 重识别 vs 当年 ----
    valid = np.where(mapping >= 0)[0]
    cons_picks = random.sample(list(valid), 60)
    cons = dict(n=0, same=0)
    for kb_pos in cons_picks:
        rp = mapping[kb_pos]
        page, col, ch = refs[rp]
        res = cr.locate(int(page), int(col), int(ch))
        if res is None:
            continue
        glyph, kb_char, _ = res
        if (glyph < 150).mean() < 0.03:
            continue
        bgr = cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)
        # 行图化（crop_glyph + to_line_image proven 路径）
        gl = JG.crop_glyph(glyph)
        if gl is None:
            continue
        im = M.to_line_image([gl])
        if im is None:
            continue
        bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        t4 = rec_batch(s_v4, cl_v4, in_v4, [bgr])[0][0]
        cons["n"] += 1
        if t4 == kb_char:
            cons["same"] += 1
    print("一致性 n=%d  一致率 %.3f" % (cons["n"], cons["same"] / max(1, cons["n"])))

    # ---- 投票部分 ----
    stats = dict(v4_ok=0, cht_ok=0, both_ok=0, both_bad=0, skip=0, n=0)
    detail = []
    for kb_pos, dc, nc in rows:
        if stats["n"] >= a.n:
            break
        rp = mapping[kb_pos]
        page, col, ch = refs[rp]
        res = cr.locate(int(page), int(col), int(ch))
        if res is None:
            stats["skip"] += 1
            continue
        glyph, kb_char, _ = res
        if (glyph < 150).mean() < 0.03:
            stats["skip"] += 1
            continue
        gl = JG.crop_glyph(glyph)
        if gl is None or gl.shape[0] < 12:
            stats["skip"] += 1
            continue
        im = M.to_line_image([gl])
        if im is None:
            stats["skip"] += 1
            continue
        bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        t4 = rec_batch(s_v4, cl_v4, in_v4, [bgr])[0][0]
        tc = rec_batch(s_cht, cl_cht, in_cht, [bgr])[0][0]
        t4s, tcs = cc.convert(t4), cc.convert(tc)
        o4 = 1 if t4 == nc or t4s == nc else 0
        oc = 1 if tc == nc or tcs == nc else 0
        stats["n"] += 1
        stats["v4_ok"] += o4
        stats["cht_ok"] += oc
        stats["both_ok"] += o4 and oc
        stats["both_bad"] += (not o4) and (not oc)
        detail.append(dict(kb_pos=int(kb_pos), kb=dc, np=nc, v4=t4, cht=tc,
                           page=int(page), col=int(col), ch=int(ch)))
        if stats["n"] % 50 == 0:
            print("  %d/%d  v4 %.3f  cht %.3f" %
                  (stats["n"], a.n, stats["v4_ok"] / stats["n"],
                   stats["cht_ok"] / stats["n"]), flush=True)

    n = max(1, stats["n"])
    print("=== 投票 n=%d ===" % stats["n"])
    print("v4  %.4f | cht %.4f | 双对 %.3f 双错 %.3f | cht增益 %.4f | 跳 %d"
          % (stats["v4_ok"] / n, stats["cht_ok"] / n, stats["both_ok"] / n,
             stats["both_bad"] / n,
             (stats["cht_ok"] - stats["both_ok"]) / n, stats["skip"]))
    json.dump(dict(consistency=cons, stats=stats, detail=detail),
              open(os.path.join(BASE, "work", "b2_dual_vote_result.json"),
                   "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
