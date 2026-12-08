# -*- coding: utf-8 -*-
"""识典 OCR 目录区首联提取 —— **修正版**（处理双行/夹注排版）。

修正前的错误：把「（…）」内的内容也当成首联。
实际排版规律（由样例反推）：
    （上一句的小字/夹注）  第X回  本回首联（大字）
所以：
  1. 回号「第X回」之后、到下一个「第Y回」之前的**括号外**文字 = 本回首联
  2. 首联可能跨多段，需续接
  3. 括号内容单独收集（那是上一句的注文，或原书夹注）

产出 work/bsf_couplets_ro.json（识典版首联表）
"""
import os, sys, io, re, json, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
CN = "零一二三四五六七八九"
RE_NUM = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")
RE_PAREN = re.compile(r"[（(]([^）)]*)[）)]")


def cv(s):
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def clean(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def main():
    d = r"D:\文稿夹\新书\繡像筆生花-邱心如"
    files = sorted(f for f in os.listdir(d)
                   if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    all_paras = []
    for f in files:
        with io.open(os.path.join(d, f), encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.rstrip()
                if not raw.strip() or RE_PAGE.match(raw.strip()):
                    continue
                s = clean(raw)
                if not s or ("<figure>" in raw and "<p>" not in raw):
                    continue
                all_paras.append(s)

    # 目录区：前 300 段
    toc = all_paras[:300]

    # 逐段：拆成 (括号外, 括号内) 两部分
    segs = []      # (outside_text, inside_text)
    for s in toc:
        outside = []
        inside = []
        pos = 0
        for m in RE_PAREN.finditer(s):
            outside.append(s[pos:m.start()])
            inside.append(m.group(1))
            pos = m.end()
        outside.append(s[pos:])
        segs.append(("".join(outside), "".join(inside)))

    # 在括号外流中找「第X回」，其后到下一个回号之间的文字 = 该回首联
    flat = "".join(o for o, _ in segs)
    # 记录 flat 中每个回号的位置
    marks = []
    for m in RE_NUM.finditer(flat):
        v = cv(m.group(1))
        if 1 <= v <= 32:
            marks.append((m.start(), m.end(), v))
    print("目录区括号外回号 %d 个: %s"
          % (len(marks), [x[2] for x in marks]))

    ro = {}
    for i, (s0, e0, v) in enumerate(marks):
        nxt = marks[i + 1][0] if i + 1 < len(marks) else len(flat)
        seg = flat[e0:nxt]
        h = "".join(HAN.findall(seg))
        if h and v not in ro:
            ro[v] = h
    print()
    print("=" * 90)
    print("识典 OCR 目录区首联（修正后）")
    print("=" * 90)
    for v in sorted(ro):
        print("  第%2d回  %s" % (v, ro[v][:32]))

    # ---------- 与我方表比对 ----------
    mine = {int(k): v for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    print()
    print("=" * 90)
    print("逐回比对")
    print("=" * 90)
    rows = []
    for v in sorted(ro):
        if v not in mine:
            print("  第%2d回  我方无" % v)
            continue
        a, b = ro[v], mine[v]
        n = min(len(a), len(b))
        same = sum(1 for i in range(n) if a[i] == b[i])
        ratio = same / float(max(len(a), len(b)))
        sm = difflib.SequenceMatcher(None, a, b)
        ops = ["%s:%s→%s" % (t, a[i1:i2], b[j1:j2])
               for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
        flag = "OK " if ratio >= 0.75 else ("~~ " if ratio >= 0.5 else "!! ")
        print("  %s第%2d回 一致率%.2f" % (flag, v, ratio))
        print("       识典: %s" % a[:32])
        print("       我方: %s" % b[:32])
        if ops and ratio < 0.95:
            print("       差异: %s" % " | ".join(ops[:6]))
        rows.append({"v": v, "ro": a, "mine": b, "ratio": round(ratio, 3),
                     "ops": ops})

    if rows:
        avg = sum(x["ratio"] for x in rows) / len(rows)
        print()
        print("覆盖 %d 回, 平均一致率 %.4f" % (len(rows), avg))
        print("一致率 >=0.75: %d 回; 0.5-0.75: %d 回; <0.5: %d 回"
              % (sum(1 for x in rows if x["ratio"] >= 0.75),
                 sum(1 for x in rows if 0.5 <= x["ratio"] < 0.75),
                 sum(1 for x in rows if x["ratio"] < 0.5)))

    json.dump({"ro": {str(k): v for k, v in ro.items()}, "rows": rows},
              open(os.path.join(BASE, "work", "bsf_couplets_ro.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_couplets_ro.json")


if __name__ == "__main__":
    main()
