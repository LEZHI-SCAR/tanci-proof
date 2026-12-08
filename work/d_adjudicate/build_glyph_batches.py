"""
D-⑮：P0 —— 玉釧緣「歧义字」按字形分批的人工裁决包

**问题**（实测）：
  · 《玉釧緣》正文 830,553 字里，**19,684 处（2.37%）是歧义字**
    （繁体形在原生繁体语料中通行 ≥2% ⇒ 简体侧可能是刻本真形，也可能是 OCR 误识）
  · 现有裁决包 22,012 条只覆盖 **780 处（4.0%）** ⇒ 96% 的歧义字处根本没收录
  · 混合判读 19,684 处 ⇒ 判断标准随字形漂移，慢且不稳

**做法（按字形分批）**：
  同一种歧义字形集中成一批 ⇒ 一批一个判断标准（如「全是『云』，逐处看刻本刻的是『雲』还是『云』」）
  ⇒ 可分派、可并行、口径统一

**坐标链（已 100.00% 验证）**：
    待核表「刻第N字」== 裁决包 rec_pos 坐标系
    正文索引 = rec_pos + 9      （4,966 条恒定）
    rec_pos → refs_fixed.npz → (page, col, cell) → 裁图

**产出**：
  work/d_adjudicate/glyph_batches/<glyph>_<n>.tsv   每批一份（含裁图路径）
  work/d_adjudicate/glyph_batch_index.tsv            批次索引
  work/d_adjudicate/glyph_batches.json               工作台用的批次表
"""
import os, sys, csv, json, collections, re
import numpy as np
from PIL import Image, ImageDraw

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
sys.path.insert(0, BASE)
sys.path.insert(0, PACK)

import ambig_rule
AMBIG, _ratio = ambig_rule.build_ambig()

OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
OUT_DIR = os.path.join(PACK, "glyph_batches")
CROP_DIR = os.path.join(PACK, "glyph_crops")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
INK = 150


def load_body():
    p = r"D:\文稿夹\新书\玉釧緣-機械校對版.txt"
    s = open(p, encoding="utf-8").read()
    return "".join(m.group(0) for m in HAN.finditer(s))


def collect_positions(body):
    """正文里所有歧义字位置（正文索引）"""
    out = []
    for i, ch in enumerate(body):
        if ch in AMBIG:
            out.append((i, ch))
    return out


def build_crops(positions, limit_per_glyph=None):
    """按字形裁图（zoom_all 的红框定位 + 裁切）"""
    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fp, fc, fce = z["page"], z["col"], z["cell"]

    # 正文索引 → rec_pos（正文索引 = rec_pos + 9 ⇒ rec_pos = 正文索引 - 9）
    # 但正文里还夹着非刻本流的字（卷题等）⇒ 用待核表的恒定偏移做锚，稳妥做法：
    # 待核表给的是「刻第N字」（=rec_pos 坐标），正文索引 = N+9。
    # 这里直接用 rec_pos 坐标取 refs。
    return z, fp, fc, fce


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CROP_DIR, exist_ok=True)

    # ── 1) 读待核表（已有 rec_pos 坐标与字形）──
    todo = list(csv.DictReader(
        open(os.path.join(BASE, "work", "ycy_glyph_todo.tsv"), encoding="utf-8"), delimiter="\t"))
    print("待核表 %d 条（rec_pos 坐标 + 字形）" % len(todo))

    # ── 2) 读正文（取上下文）──
    body = load_body()
    print("正文汉字流 %d 字" % len(body))

    # ── 3) 读 refs ──
    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fp, fc, fce = z["page"], z["col"], z["cell"]
    print("refs %d 条" % len(fp))

    # ── 4) 校记侧信息（整理本字）──
    kj = {}
    for ln in open(r"D:\文稿夹\新书\玉钏缘-校記（雙源對校）.txt", encoding="utf-8"):
        m = re.match(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」", ln.strip())
        if m:
            kj[int(m.group(1))] = (m.group(2), m.group(3))

    # ── 5) 按字形分组 ──
    by_glyph = collections.defaultdict(list)
    for r in todo:
        by_glyph[r["刻本原字形"]].append(r)
    print("\n歧义字形 %d 种" % len(by_glyph))

    # ── 6) 裁图 + 写批次 ──
    idx_rows = []
    js_payload = {}
    page_cache = {}

    def get_page(p):
        if p not in page_cache:
            jp = os.path.join(OCR_DIR, "p%04d.json" % p)
            if not os.path.exists(jp):
                return None
            d = json.load(open(jp, encoding="utf-8"))
            cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
            page_cache[p] = (cols, tuple(d["frame"]))
        return page_cache[p]

    ok_total = fail_total = 0
    for gi, (glyph, rows) in enumerate(sorted(by_glyph.items(), key=lambda kv: -len(kv[1]))):
        rows.sort(key=lambda r: int(r["刻第N字"]))
        entries = []
        for r in rows:
            N = int(r["刻第N字"])
            if N >= len(fp):
                fail_total += 1
                continue
            page, col, cell = int(fp[N]), int(fc[N]), int(fce[N])
            pc = get_page(page)
            if pc is None:
                fail_total += 1
                continue
            cols, frame = pc
            if col >= len(cols):
                fail_total += 1
                continue
            it = cols[col]
            cells = it.get("_cells") or []
            if cell >= len(cells):
                fail_total += 1
                continue
            # 上下文：正文该位置前后各 6 字
            idx = N + 9
            ctx = body[max(0, idx - 6): idx] + "【" + body[idx: idx + 1] + "】" + body[idx + 1: idx + 7]
            entries.append({
                "rec_pos": N,
                "page": page, "col": col, "cell": cell,
                "glyph": glyph,
                "s2t": r.get("s2t会改成", ""),
                "kb": (kj.get(N, ("", ""))[1]) if N in kj else "",
                "ctx": ctx,
            })
        if not entries:
            continue

        # 裁图（zoom_all 已有红框图，直接引用）
        for e in entries:
            e["zoom"] = "glyph_crops/z_%05d.png" % e["rec_pos"]
        # 生成裁图：从 zoom_all 复制并改名为 rec_pos 命名
        for e in entries:
            src = os.path.join(PACK, "zoom_all", "z_%05d.png" % e["rec_pos"])
            dst = os.path.join(PACK, e["zoom"].replace("/", os.sep))
            if os.path.exists(src) and not os.path.exists(dst):
                import shutil
                shutil.copy2(src, dst)
            elif not os.path.exists(src):
                e["zoom"] = ""

        fn = "g%02d_%s.tsv" % (gi, glyph)
        p = os.path.join(OUT_DIR, fn)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["batch", "rec_pos", "page", "col", "cell", "glyph", "s2t", "kb", "ctx", "zoom"])
            for e in entries:
                w.writerow([gi, e["rec_pos"], e["page"], e["col"], e["cell"],
                            e["glyph"], e["s2t"], e["kb"], e["ctx"], e["zoom"]])
        idx_rows.append([gi, glyph, len(entries), fn, e["s2t"] if entries else ""])
        js_payload[str(gi)] = {"g": glyph, "n": len(entries), "f": fn}
        ok_total += len(entries)

    with open(os.path.join(PACK, "glyph_batch_index.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["batch", "glyph", "n", "file", "s2t"])
        w.writerows(idx_rows)
    with open(os.path.join(PACK, "glyph_batches.json"), "w", encoding="utf-8") as f:
        f.write("window.GBATCH=" + json.dumps(js_payload, ensure_ascii=False) + ";\n")

    print("\n写出 %d 个批次，覆盖 %d 处（失败 %d）" % (len(idx_rows), ok_total, fail_total))
    print("批次索引：%s" % os.path.join(PACK, "glyph_batch_index.tsv"))
    print("\n前 15 批（按量）：")
    for r in idx_rows[:15]:
        print("   批#%-3d %-3s %5d 条  s2t→%s  %s" % (r[0], r[1], r[2], r[4], r[3]))


if __name__ == "__main__":
    main()
