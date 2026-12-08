# -*- coding: utf-8 -*-
"""
D-⑮：玉釧緣 歧义字位置 → 扫描图定位（权威映射重建）

**问题**：待核表的「刻第N字」是**校记坐标**（正文/内容序），
而 `ycy_refs_fixed.npz` 的下标是**刻本流物理序** ⇒ 两者不可直接互用
（实测 refs[N] 指向的栏里根本没有目标字）。

**正解**：用**校记的刻本侧上下文**在**全栏文本**中定位
  ① 建 4-gram 倒排索引（46,661 栏，684,536 项，5 秒）
  ② 对每条待核位置，取上下文的 4-gram 找候选栏
  ③ 在候选栏中验证上下文前缀，取栏内起点
  ④ 目标字栏内位 = 栏内起点 + ctx.index(条目字)

产出：work/d_adjudicate/glyph_locate.tsv
  N / page / col / 目标字栏内位 / 栏文本 / 上下文 / 命中方式
"""
import csv, json, os, re, collections, time
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
KJ = r"D:\文稿夹\新书\玉钏缘-校記（雙源對校）.txt"
TODO = os.path.join(BASE, "work", "ycy_glyph_todo.tsv")
OUT = os.path.join(PACK, "glyph_locate.tsv")

cc = opencc.OpenCC("s2t")
HAN = re.compile(r"[\u3400-\u9fff]")


def build_index():
    pages = sorted([f for f in os.listdir(OCR) if f.startswith("p") and f.endswith(".json")],
                   key=lambda x: int(x[1:5]))
    cols = []
    for f in pages:
        d = json.load(open(os.path.join(OCR, f), encoding="utf-8"))
        page = int(d["page"])
        cs = sorted(d.get("items", []), key=lambda x: -x["ox"])
        for ci, it in enumerate(cs):
            key = "".join(HAN.findall(cc.convert(it.get("text", ""))))
            if len(key) >= 6:
                cols.append((page, ci, key))
    inv = collections.defaultdict(list)
    for i, (p, c, key) in enumerate(cols):
        for j in range(len(key) - 3):
            inv[key[j:j + 4]].append(i)
    return cols, inv


def load_kj():
    kj = {}
    for ln in open(KJ, encoding="utf-8"):
        m = re.match(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」.*?刻…(.*?)…\s*整…", ln.strip())
        if m:
            kj[int(m.group(1))] = (m.group(2), m.group(4))
    return kj


def main():
    t0 = time.time()
    cols, inv = build_index()
    print("栏 %d，4-gram %d 项，%.0fs" % (len(cols), len(inv), time.time() - t0))
    kj = load_kj()
    todo = list(csv.DictReader(open(TODO, encoding="utf-8"), delimiter="\t"))

    rows = []
    hit = 0
    tot = 0
    for r in todo:
        N = int(r["刻第N字"])
        if N not in kj:
            continue
        ch, ctx_raw = kj[N]
        ctx = "".join(HAN.findall(cc.convert(ctx_raw)))
        if len(ctx) < 6:
            continue
        tot += 1
        grams = [ctx[j:j + 4] for j in range(min(8, len(ctx) - 3))]
        cand = collections.Counter()
        for gm in grams:
            for i in inv.get(gm, []):
                cand[i] += 1
        best_i = None
        best_pos = -1
        how = ""
        for L in (12, 10, 8, 6, 5, 4):
            w = ctx[:L]
            if len(w) < 4:
                continue
            for i, cnt in cand.most_common(40):
                key = cols[i][2]
                pos = key.find(w)
                if pos >= 0:
                    best_i, best_pos, how = i, pos, "L%d" % L
                    break
            if best_i is not None:
                break
        if best_i is None:
            continue
        p, c, key = cols[best_i]
        # 目标字在栏内的位置：★ 用 ctx 内的偏移（栏文本二次 find 会撞上 OCR 同形讹字）
        tgt = "".join(HAN.findall(cc.convert(ch)))
        k = ctx.find(tgt) if tgt else -1
        off = (best_pos + k) if k >= 0 else best_pos
        hit += 1
        rows.append({"N": N, "page": p, "col": c, "off": off,
                     "nchars": len(key), "glyph": r["刻本原字形"],
                     "ctx": ctx, "coltext": key, "how": how})
    print("定位成功 %d / %d（%.1f%%），耗时 %.0fs" % (hit, tot, 100.0 * hit / max(1, tot),
                                                time.time() - t0))
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["N"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print("写出", OUT)
    # 抽样核对
    for x in rows[:5]:
        seg = x["coltext"][max(0, x["off"] - 3): x["off"] + 4]
        print("  N=%-6d page=%-5d col=%-2d off=%-3d 目标=%-3s 栏=%s | 上下文=%s"
              % (x["N"], x["page"], x["col"], x["off"], x["glyph"], seg, x["ctx"][:10]))


if __name__ == "__main__":
    main()
