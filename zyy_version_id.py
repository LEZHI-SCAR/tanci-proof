# -*- coding: utf-8 -*-
"""《再生缘》版本鉴别：精校本 vs 两个 OCR 源 —— 是否同一版本？

方法（与《榴花梦》三版对照同一套）
--------------------------------
1. 字符多重集 Jaccard（字形无关的版本指纹）
2. 回目标题锚点（精校本 80 个七言回目，逐个在 OCR 里找连续子串）
3. 分册对应（哪一册对应精校本的哪一段）

前置处理
--------
OCR 是繁体、简体转繁不完美（异体/俗字/避讳），故
**先把 OCR 转简体**，再与简体精校本比 —— 这样差异只反映
「漏识 + 错识 + 版本差异」，不含字形噪声。
"""
import os, re, glob, sys, collections, json
import numpy as np

BASE = r"D:\文稿夹\新书"
CHEN = os.path.join(BASE, "再生缘-陈端生.txt")
NLC = os.path.join(BASE, "再生緣_NLC892_抄本")
CAD = os.path.join(BASE, "再生緣全傳_CADAL_IA")
HAN = re.compile(r"[一-鿿]")

_cc = None


def to_simp(s):
    global _cc
    if _cc is None:
        try:
            import opencc
            _cc = opencc.OpenCC("t2s")
        except Exception:
            import zhconv
            _cc = zhconv
    if hasattr(_cc, "convert"):
        return _cc.convert(s)
    return _cc.convert(s, "zh-cn")


def load(p):
    return open(p, encoding="utf-8", errors="replace").read()


def han(s):
    return "".join(HAN.findall(s))


def chen_hui_titles():
    """精校本的回目标题（80 条，7 字联）。"""
    s = load(CHEN)
    out = []
    seen = set()
    for l in s.split("\n"):
        l = l.strip()
        m = re.match(r"^第([0-9一二三四五六七八九十百零]+)回[\s　]+(.{4,10})$", l)
        if m:
            t = m.group(2).strip()
            key = (m.group(1), t)
            if key in seen:
                continue
            seen.add(key)
            out.append((m.group(1), t))
    return out


def jacc(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))


def cover(a, b):
    """a 的字符有多少比例出现在 b 中（多重集覆盖率）。"""
    ca, cb = collections.Counter(a), collections.Counter(b)
    inter = sum(min(v, cb.get(k, 0)) for k, v in ca.items())
    return inter / max(1, len(a))


def main():
    # ---------- 精校本 ----------
    s = load(CHEN)
    lines = [l.strip() for l in s.split("\n")]
    start = 0
    for i, l in enumerate(lines):
        if l.startswith("序言"):
            start = i + 1
            break
    chen = han("".join(l for l in lines[start:] if l))
    chen_body = chen
    titles = chen_hui_titles()
    print("精校本正文 %d 字，回目标题 %d 条" % (len(chen), len(titles)))
    print("   样例回目:", [t[1] for t in titles[:4]])

    # ---------- OCR 源 ----------
    def collect(d, tag, dedup=False):
        fs = sorted(glob.glob(os.path.join(d, "*.txt")))
        vols = []
        for f in fs:
            name = os.path.basename(f)
            if dedup:
                key = re.sub(r"^CADAL\d+\s*", "", name)
            else:
                key = name
            txt = han(to_simp(load(f)))
            vols.append((key, txt))
        return vols

    nlc = collect(NLC, "NLC")
    cad = collect(CAD, "CADAL", dedup=False)
    # CADAL 有两套同名不同批次的文件，按规范化名去重取前者
    cad_seen = {}
    for k, t in cad:
        kk = re.sub(r"^CADAL\d+\s*", "", k)
        if kk not in cad_seen:
            cad_seen[kk] = t
    cad = list(cad_seen.items())

    for tag, vols in (("NLC892", nlc), ("CADAL", cad)):
        allt = "".join(t for _, t in vols)
        print("\n=== %s ===  %d 册  合计 %d 字（简体化后）"
              % (tag, len(vols), len(allt)))
        print("   与精校本 字符集 Jaccard      : %.4f" % jacc(chen, allt))
        print("   与精校本 多重集覆盖率(精校->OCR): %.4f" % cover(chen, allt))
        print("   与精校本 多重集覆盖率(OCR->精校): %.4f" % cover(allt, chen))
        # 分册与整册的 Jaccard，看是否有「一册对应一段」的结构
        best = []
        for i, (k, t) in enumerate(vols):
            best.append((jacc(chen, t), i, k))
        best.sort(reverse=True)
        print("   与精校本最接近的 5 册: %s"
              % [(k[:26], round(j, 3)) for j, i, k in best[:5]])
        # 回目标题锚点
        hit = 0
        hits = []
        for num, ti in titles:
            t = han(to_simp(ti))
            if len(t) < 4:
                continue
            found = False
            for L in (4, 3):
                if any(t[i:i + L] in allt for i in range(len(t) - L + 1)):
                    found = True
                    break
            if found:
                hit += 1
                hits.append(t)
        print("   回目标题锚点命中: %d / %d" % (hit, len(titles)))
        if hits:
            print("      例:", hits[:6])


if __name__ == "__main__":
    main()
