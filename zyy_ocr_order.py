# -*- coding: utf-8 -*-
"""《再生缘》OCR 版行序验证：竖排右起，OCR 输出是顺还是倒？

关键问题
--------
用户提供的 OCR txt 里，每行 2~7 字（竖排的一**栏**被切开），
且行序看起来是**打乱的**。若顺序错乱，则这些 txt 作为
「上下文训练输入」价值大减 —— 模型学不到正确的左右文。

方法
----
拿陈端生精校本（人工精校、字面干净）转成繁体后作探针，
在 OCR 文本流里做 difflib 最长连续匹配：
  * 正序流 = 所有行按出现顺序拼接
  * 逆序流 = 每页内行序反转（竖排右起读）
比较两者能匹配多长 —— 长度差就是「顺序假设」的对错判据。
"""
import os, re, sys, difflib, collections

BASE = r"D:\文稿夹\新书"
CHEN = os.path.join(BASE, "再生缘-陈端生.txt")
NLC1 = os.path.join(BASE, "再生緣_NLC892_抄本",
                     "NLC892-411999028375-148319 再生緣 第1冊.txt")
CAD1 = os.path.join(BASE, "再生緣全傳_CADAL_IA",
                     "CADAL02110923 再生緣全傳（一）.txt")

HAN = re.compile(r"[一-鿿]")
PAGE_SEP = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+$")


def load(p):
    return open(p, encoding="utf-8", errors="replace").read()


def han_only(s):
    return "".join(HAN.findall(s))


def to_trad(s):
    try:
        import opencc
        cc = opencc.OpenCC("s2t")
        return cc.convert(s)
    except Exception:
        try:
            import zhconv
            return zhconv.convert(s, "zh-hant")
        except Exception:
            return s


def pages_of(path):
    """-> [(页号, [行,...]), ...]"""
    out = []
    cur = None
    for l in load(path).split("\n"):
        s = l.strip()
        m = PAGE_SEP.match(s)
        if m:
            cur = (int(m.group(1)), [])
            out.append(cur)
            continue
        if cur is None:
            cur = (0, [])
            out.append(cur)
        if s and s != "无识别文字":
            cur[1].append(s)
    return out


def best_match(needle, hay):
    """needle 在 hay 中的最长连续匹配长度（difflib）。"""
    sm = difflib.SequenceMatcher(None, needle, hay, autojunk=False)
    m = sm.find_longest_match(0, len(needle), 0, len(hay))
    return m.size, m.a, m.b


def probe(tag, ocr_path, chen_text_trad, probes):
    pgs = pages_of(ocr_path)
    fwd = "".join("".join(lines) for _, lines in pgs)
    rev = "".join("".join(reversed(lines)) for _, lines in pgs)
    print("\n=== %s ===" % tag)
    print("   页数 %d  正序流 %d 字  逆序流 %d 字"
          % (len(pgs), len(fwd), len(rev)))
    print("   探针            正序最长匹配   逆序最长匹配")
    for name, ptxt in probes:
        a, _, _ = best_match(ptxt, fwd)
        b, _, _ = best_match(ptxt, rev)
        print("   %-14s %8d 字      %8d 字   %s"
              % (name, a, b, "逆序更优" if b > a + 4 else
                 ("正序更优" if a > b + 4 else "相当")))
    return fwd, rev, pgs


def main():
    s = load(CHEN)
    lines = [l.strip() for l in s.split("\n")]
    # 定位正文起点：跳过「序言」之前的内容
    start = 0
    for i, l in enumerate(lines):
        if l.startswith("序言"):
            start = i + 1
            break
    body_lines = [l for l in lines[start:] if l]
    body = "".join(body_lines)
    body = han_only(body)
    print("精校本正文（去序言后）%d 字" % len(body))
    trad = to_trad(body)
    print("转繁体后前 120 字:")
    print("   ", trad[:120])

    # 多处取样，避开回目定位依赖
    probes = []
    for frac, w in ((0.02, 40), (0.25, 40), (0.50, 40), (0.75, 40), (0.95, 40)):
        i = int(len(trad) * frac)
        probes.append(("%.0f%%处" % (frac * 100), trad[i:i + w]))

    probe("NLC892 第1冊", NLC1, trad, probes)
    probe("CADAL 一", CAD1, trad, probes)

    # 再看看逆序后有没有「读起来通顺」的片段
    pgs = pages_of(NLC1)
    print("\n=== NLC892 第1冊 第3页 行序试验 ===")
    for pno, lines_ in pgs[2:4]:
        print("  页%d 正序: %s" % (pno, " | ".join(lines_[:8])))
        print("  页%d 逆序: %s" % (pno, " | ".join(reversed(lines_[:8]))))


if __name__ == "__main__":
    main()
