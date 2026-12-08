# -*- coding: utf-8 -*-
"""几何级校验：确认每一回「回号栏」在阅读序上紧邻「首联栏」之前。

背景
----
《全文整理》给出 32 回的权威标题行 + 首联句（简体/异体混杂）。
但 OCR 底稿里，回号有时独占一栏（p1220 col5 那种「回号+双联同栏」），
有时回号栏与首联栏被拆到不同栏、甚至跨页（回30：标题栏 p1173 尾，首联栏 p1174 首）。

因此不能用「页号」判定，必须用 **栏级 bbox + 阅读序** 判定：
    找到含「回号」的栏 -> 其下一栏应当就是首联栏（或同栏后半段）。

本脚本输出每回的：回号栏、紧邻栏、栏序号、bbox、以及首联与首联栏的相似度。
"""
import os, re, json, difflib, sys

BASE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(BASE, "ocr_cht")
FULL = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-全文整理.txt"

RE_HUI_ANY = re.compile(r"第[0-9零一二三四五六七八九十百兩两]{1,5}回")
# 混淆容忍：把 OCR 常错字映射回规范字，便于粗判「这一栏是不是回号栏」
FIX = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "元": "十",
    "千": "十", "尺": "八", "式": "八", "代": "八", "北": "八",
    "心": "七", "其": "七", "玉": "五", "然": "四", "川": "三", "州": "三",
    "琳": "三", "笨": "第", "兇": "凶",
}
CN = "零一二三四五六七八九"


def fix_digits(s):
    return "".join(FIX.get(c, c) for c in s)


def cn2int(s):
    s = fix_digits(s)
    if not all(ch in CN or ch == "十" for ch in s):
        return None
    total = cur = 0
    for ch in s:
        if ch == "十":
            cur = (cur or 1) * 10
            total += cur
            cur = 0
        else:
            cur = CN.index(ch)
    return total + cur


def cols(page):
    f = os.path.join(OCR, "p%04d.json" % page)
    d = json.load(open(f, encoding="utf-8"))
    return d["items"], d.get("W", 0), d.get("H", 0)


def item_info(page):
    its, W, H = cols(page)
    out = []
    for i, it in enumerate(its):
        t = (it.get("text") or "").strip()
        out.append({
            "i": i, "t": t,
            "rx0": it.get("rx0"), "rx1": it.get("rx1"),
            "ry0": it.get("ry0"), "ry1": it.get("ry1"),
        })
    return out, W, H


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def load_full_titles():
    """从《全文整理》抽取 (回号, 首联句)。"""
    t = open(FULL, encoding="utf-8").read()
    lines = [l.strip() for l in t.split("\n")]
    out = {}
    for i, l in enumerate(lines):
        m = re.match(r"^第([0-9零一二三四五六七八九十百]+)回(?:\u3000|\s)*(.*)$", l)
        if not m:
            continue
        num = m.group(1)
        rest = m.group(2)
        if not rest:
            continue
        # 首联 = 标题行里第一个 7 字句（可能后面还有第二联）
        head = rest.split("\u3000")[0]
        # 全文整理的标题行格式：「第X回　联1　联2」
        parts = [x for x in re.split(r"[\u3000\s]+", rest) if x]
        if not parts:
            continue
        c1 = parts[0]
        out[num] = {"line": l, "c1": c1, "c2": parts[1] if len(parts) > 1 else ""}
    return out


def find_hui_cols(pages):
    """在给定页范围内找所有含回号的栏。"""
    res = []
    for p in pages:
        infos, W, H = item_info(p)
        for inf in infos:
            t = inf["t"]
            if not t:
                continue
            m = RE_HUI_ANY.search(t)
            if not m:
                continue
            v = cn2int(m.group(0)[1:-1])
            if not v:
                continue
            res.append((p, inf["i"], v, t, inf))
    return res


if __name__ == "__main__":
    titles = load_full_titles()
    print("《全文整理》标题行 %d 条" % len(titles))
    # 回号 -> 首联
    c1map = {}
    for k, v in titles.items():
        c1map[k] = v["c1"]
    # 先用回号值做 key 归一
    norm = {}
    for k, v in titles.items():
        n = cn2int(k)
        if n:
            norm[n] = v
    print("归一后 %d 回" % len(norm))
    json.dump({str(k): v for k, v in norm.items()},
              open(os.path.join(BASE, "work", "full_titles.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)

    # 扫描全书 1..1319 页的含回号栏
    # 排除目录页 p10/p11：目录列全部回号 + 联句，会淹没正文候选
    TOC_PAGES = {10, 11}
    pages = [p for p in range(1, 1320) if p not in TOC_PAGES]
    hits = find_hui_cols(pages)
    print("全书含回号栏 %d 个" % len(hits))
    by_page = {}
    for p, i, v, t, inf in hits:
        by_page.setdefault(p, []).append((i, v, t, inf))

    # 对每回，找最可能的回号栏：其下一栏与《全文整理》首联相似度最高
    print()
    print("=" * 120)
    print("%-5s %-7s %-6s %-6s %-7s %-8s %s"
          % ("回", "页", "栏", "下一栏", "回号串", "首联sim", "回号栏文本"))
    print("=" * 120)
    best = {}
    for v in range(1, 33):
        c1 = norm.get(v, {}).get("c1", "")
        cands = []
        for p, lst in by_page.items():
            for (i, vv, t, inf) in lst:
                if vv != v:
                    continue
                # 下一栏
                infos, W, H = item_info(p)
                nxt = infos[i + 1]["t"] if i + 1 < len(infos) else ""
                s = sim(c1, nxt[:len(c1)]) if c1 else 0
                s2 = sim(c1, t[3:]) if len(t) > 3 else 0     # 同栏后半段
                s = max(s, s2)
                cands.append((s, p, i, t, nxt[:24]))
        cands.sort(reverse=True)
        if cands:
            s, p, i, t, nxt = cands[0]
            best[v] = (p, i, t)
            print("%-5d %-7d %-6d %-6s %-7s %-8.3f %r"
                  % (v, p, i, "同栏" if s2 >= s else "下栏", "", s, t[:30]))
            if len(cands) > 1:
                print("        备选: " + " | ".join(
                    "p%d/c%d(%.2f)" % (c[1], c[2], c[0]) for c in cands[1:4]))
        else:
            print("%-5d  -- 无候选 --" % v)
    json.dump({str(k): {"page": v[0], "col": v[1], "text": v[2]}
               for k, v in best.items()},
              open(os.path.join(BASE, "work", "hui_cols_geom.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
