# -*- coding: utf-8 -*-
"""全局首联检索：一锤定音 32 回的「回号栏」位置。

原理
----
《全文整理》每回标题行给出权威联句（如回1 = 威神明瑶宫秀徽 / 梦兆开留芬）。
影印本里，回号栏与双联句**同栏**（如 p12 c3 = 第一回藏神明瑞宮誦秀徵夢兆椅閣留芬），
或回号独立成栏、联句紧随其后（p563 c0=第於五回, c1=宿夜景無詞話暫作）。

因此：
    扫描全书所有栏 -> 对每回算「该栏 + 其后一栏」与权威联句的最大相似度
    -> 最高者即为该回的回首栏
"""
import os, re, json, difflib, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pagecols import load_page
try:
    import zhconv
    def s2t(s):
        return zhconv.to_traditional(s)
except Exception:
    def s2t(s):
        return s

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")

RE_HUI_HEAD = re.compile(r"^第([0-9零一二三四五六七八九十百兩两]+)回")
FIX = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "元": "十",
    "千": "十", "尺": "八", "式": "八", "代": "八", "北": "八",
    "心": "七", "其": "七", "玉": "五", "然": "四", "川": "三", "州": "三",
    "琳": "三", "是": "八", "兒": "八", "笨": "第", "元": "九",
    "1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
    "6": "六", "7": "七", "8": "八", "9": "九", "l": "一",
    "〇": "零", "○": "零",
}
CN = "零一二三四五六七八九"


def cn2int(s):
    s = "".join(FIX.get(c, c) for c in s)
    if not s or not all(ch in CN or ch == "十" for ch in s):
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


def sim(a, b):
    """简繁归一后比对（OCR 繁体 vs 《全文整理》简体）。"""
    if not a or not b:
        return 0.0
    a, b = s2t(a), s2t(b)
    return difflib.SequenceMatcher(None, a, b).ratio()


def load_titles():
    """《全文整理》-> {回号: {'c1','c2','body'}}"""
    lines = [l.strip() for l in open(
        r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-全文整理.txt",
        encoding="utf-8").read().split("\n")]
    out = {}
    for i, l in enumerate(lines):
        m = re.match(r"^第([0-9零一二三四五六七八九十百]+)回[\u3000\s]*(.*)$", l)
        if not m:
            continue
        n = cn2int(m.group(1))
        if not n or n in out:
            continue
        rest = m.group(2)
        parts = [x for x in re.split(r"[\u3000\s]+", rest) if x]
        c1 = c2 = ""
        if parts:
            c1 = parts[0]
            if len(c1) > 10:
                c1, c2 = c1[:7], c1[7:14]
            else:
                c2 = parts[1] if len(parts) > 1 else ""
        # 标题行无联句时，取下一行作正文首句
        body = lines[i + 1] if i + 1 < len(lines) else ""
        out[n] = {"c1": c1, "c2": c2, "body": body, "line": l}
    return out


def main():
    titles = load_titles()
    TOC = {10, 11}
    # 收集全书所有栏
    allcols = []
    for p in range(1, 1320):
        if p in TOC:
            continue
        items = load_page(p)
        if not items:
            continue
        for i, it in enumerate(items):
            t = (it.get("text") or "").strip()
            if t:
                allcols.append((p, i, t, it["rx1"] - it["rx0"]))
    print("全书栏数 %d" % len(allcols))

    by_page = {}
    for p, i, t, w in allcols:
        by_page.setdefault(p, []).append((i, t, w))

    print()
    print("=" * 120)
    print("%-5s %-7s %-5s %-8s %-8s %-8s %s"
          % ("回", "页", "栏", "本栏sim", "下栏sim", "后两栏", "栏文本"))
    print("=" * 120)
    picked = {}
    for v in range(1, 33):
        ti = titles.get(v, {})
        c1, c2, body = ti.get("c1", ""), ti.get("c2", ""), ti.get("body", "")
        ref = c1 + c2 if (c1 or c2) else body[:14]
        best = None
        alts = []
        for p, lst in by_page.items():
            for k, (i, t, w) in enumerate(lst):
                # 本栏：取「去掉开头回号」的剩余段，或整栏
                mm = RE_HUI_HEAD.match(t)
                body_t = t[mm.end():] if mm else t
                s_self = sim(ref, body_t[:len(ref) + 4]) if ref else 0
                s_next = sim(ref, lst[k + 1][1][:len(ref) + 4]) if k + 1 < len(lst) else 0
                s_two = 0
                if k + 2 < len(lst):
                    s_two = sim(ref, (lst[k + 1][1] + lst[k + 2][1])[:len(ref) + 4])
                score = max(s_self, s_next, s_two)
                alts.append((score, p, i, t))
                if best is None or score > best[0]:
                    best = (score, p, i, t, s_self, s_next, s_two)
        if best is None:
            print("%-5d -- 无 --" % v)
            continue
        sc, p, i, t, s1, s2, s3 = best
        alts.sort(reverse=True)
        picked[v] = {"page": p, "col": i, "text": t, "score": sc}
        print("%-5d %-7d %-5d %-8.3f %-8.3f %-8.3f %r"
              % (v, p, i, s1, s2, s3, t[:34]))
        for a in alts[1:4]:
            print("        备选 p%d/c%d sim=%.3f %r" % (a[1], a[2], a[0], a[3][:30]))
    json.dump({str(k): v for k, v in picked.items()},
              open(os.path.join(WORK, "hui_by_couplet.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
