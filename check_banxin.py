# -*- coding: utf-8 -*-
"""判定「独占回号行」到底是回目标题还是版心残留。

依据：ocr_cht/*.json 里有每个文本块的坐标（ox/oy = 原文页面坐标）。
- 版心在**版框之外**、位于页面中部（左右半叶之间的中缝）
- 回目标题在**版框之内**、且独占一栏

做法：
1. 找出成品 txt 中含「第X回」独占行的页码
2. 到 ocr_cht 找对应 item，看它的 ox/oy 落在页面的什么位置
3. 与**已知正文栏**的 ox/oy 分布对比

产出：work/ocr_cer/banxin_check.txt
"""
import os, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(BASE, "ocr_cht")
PAGES = os.path.join(BASE, "pages")
OUT = os.path.join(BASE, "work", "ocr_cer", "banxin_check.txt")

CN = "零一二三四五六七八九"
RE = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")


def cv(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a else 1) * 10 + (CN.index(b) if b else 0)
    return 0


def main():
    # 1) 扫描 pages/*.txt，找含独占回号行的页
    hits = []
    for fn in sorted(os.listdir(PAGES)):
        if not fn.endswith(".txt"):
            continue
        pno = int(fn[1:5])
        txt = io.open(os.path.join(PAGES, fn), encoding="utf-8", errors="ignore").read()
        for ln in txt.split("\n"):
            s = ln.strip()
            m = RE.match(s)
            if m:
                v = cv(m.group(1))
                if 1 <= v <= 32:
                    hits.append((pno, v, s))
    print("pages/*.txt 中找到独占回号行 %d 条" % len(hits))
    for pno, v, s in hits[:40]:
        print("  p%04d  %s" % (pno, s))

    # 2) 对每个页，看该 item 的坐标
    print()
    print("=" * 70)
    print("坐标判定（ox = 页面横向位置，oy = 纵向）")
    print("=" * 70)
    res = []
    for pno, v, s in hits[:40]:
        jp = os.path.join(OCR, "p%04d.json" % pno)
        if not os.path.exists(jp):
            continue
        o = json.load(open(jp, encoding="utf-8"))
        items = o.get("items", [])
        W, H = o.get("W", 0), o.get("H", 0)
        target = None
        for it in items:
            t = it["text"].strip()
            if t == s or (RE.match(t) and cv(RE.match(t).group(1)) == v):
                target = it
                break
        if not target:
            # 可能与其他块合并
            cand = [it for it in items if RE.search(it["text"].strip())]
            target = cand[0] if cand else None
        if not target:
            print("  p%04d %-8s 未在 json 中定位" % (pno, s))
            continue
        # 该页所有块的 ox 分布
        oxs = sorted(it["ox"] for it in items)
        med = oxs[len(oxs) // 2] if oxs else 0
        rel = (target["ox"] - min(oxs)) / max(1, max(oxs) - min(oxs))
        res.append(dict(page=pno, hui=v, ox=target["ox"], oy=target["oy"],
                        W=W, H=H, rel=round(rel, 3), text=target["text"][:40]))
        print("  p%04d %-8s ox=%7.1f oy=%6.1f  W=%d H=%d  横向相对位置=%.2f"
              % (pno, s, target["ox"], target["oy"], W, H, rel))

    json.dump(res, open(OUT.replace(".txt", ".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 3) 汇总：回号行的横向位置分布 vs 正文栏分布
    print()
    print("=" * 70)
    print("汇总")
    print("=" * 70)
    if res:
        rels = [r["rel"] for r in res]
        print("  回号行横向相对位置: min %.2f  中位 %.2f  max %.2f"
              % (min(rels), sorted(rels)[len(rels) // 2], max(rels)))
        print("  → 若集中在 0.5 附近 = 版心（中缝）；若散布全幅 = 回目标题栏")
    print()
    print("已写:", OUT.replace(".txt", ".json"))


if __name__ == "__main__":
    main()
