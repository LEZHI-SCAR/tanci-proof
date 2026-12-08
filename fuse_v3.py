# -*- coding: utf-8 -*-
"""《筆生花》双源融合 v3 —— **锚点插值定位**，彻底解决偏移链。

v2 的问题：
  在「长度不等」的区间里，局部 NW 只能识别 indel，无法判断
  哪个字对应哪个字 -> 整条偏移链被逐字误判。
v3 的做法：
  1. 用单调锚点建立 成品位置 -> 识典位置 的**插值映射**
     （锚点之间线性插值，锚点外取最近）
  2. 对每个成品字符位置 p，直接取映射到的识典位置 q
  3. 比较 prod[p] 与 ocr[q]：
       - 相等 -> 一致
       - 不等 -> 候选修正（此时**不是**偏移，因为位置已对齐）
  4. 再用「替换后 11 字窗口能否在识典中找到」做置信判定
     （这一判据现在是有效的，因为窗口是从对齐位置取的）
"""
import os, sys, io, re, json, bisect, collections, argparse

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
RE_PAREN = re.compile(r"[（(]([^）)]*)[）)]")
K_ANCHOR = 12
D = r"D:\文稿夹\新书\繡像筆生花-邱心如"
WIN = 5


def clean(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def load_ocr():
    files = sorted(f for f in os.listdir(D)
                   if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    paras, notes = [], []
    for f in files:
        vol = f[:2]
        with io.open(os.path.join(D, f), encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.rstrip()
                if not raw.strip() or RE_PAGE.match(raw.strip()):
                    continue
                s = clean(raw)
                if not s or ("<figure>" in raw and "<p>" not in raw):
                    continue
                for m in RE_PAREN.finditer(s):
                    t = "".join(HAN.findall(m.group(1)))
                    if t:
                        notes.append({"vol": vol, "text": t})
                h = "".join(HAN.findall(s))
                if h:
                    paras.append({"vol": vol, "han": h})
    return files, paras, notes


def build_anchors(prod, ocr, k=K_ANCHOR):
    p_idx = {}
    for i in range(len(prod) - k + 1):
        p_idx.setdefault(prod[i:i + k], i)
    raw = []
    for i in range(len(ocr) - k + 1):
        j = p_idx.get(ocr[i:i + k])
        if j is not None:
            raw.append((i, j))
    tails, tidx = [], []
    for idx, (i, j) in enumerate(raw):
        t = bisect.bisect_left(tails, j)
        if t == len(tails):
            tails.append(j); tidx.append(idx)
        else:
            tails[t] = j; tidx[t] = idx
    return [raw[i] for i in sorted(tidx)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-gap", type=int, default=8,
                    help="锚点间距小于此值则跳过（密集区不可靠）")
    ap.add_argument("--max-gap", type=int, default=3000,
                    help="锚点间距大于此值则跳过（稀疏区不可靠）")
    args = ap.parse_args()

    files, paras, notes = load_ocr()
    ocr = "".join(p["han"] for p in paras)
    print("识典正文 %d 字 / %d 段" % (len(ocr), len(paras)))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    line_han = ["".join(HAN.findall(x)) for x in tlines]
    prod = "".join(line_han)
    print("成品 %d 字 / %d 行" % (len(prod), len(tlines)))

    char_line = []
    for ln, h in enumerate(line_han):
        char_line.extend([ln] * len(h))

    anchors = build_anchors(prod, ocr)
    print("单调锚点 %d 个" % len(anchors))
    # 锚点: (ocr_pos, prod_pos)
    ao = [a[0] for a in anchors]
    ap_ = [a[1] for a in anchors]

    def ocr_of_prod(p):
        """成品位置 -> 识典位置（锚点间线性插值）"""
        if p <= ap_[0]:
            return ao[0] + (p - ap_[0])
        if p >= ap_[-1]:
            return ao[-1] + (p - ap_[-1])
        i = bisect.bisect_left(ap_, p)
        p0, p1 = ap_[i - 1], ap_[i]
        o0, o1 = ao[i - 1], ao[i]
        if p1 == p0:
            return o0
        return o0 + (p - p0) * (o1 - o0) / float(p1 - p0)

    # ---------- 逐字比较 ----------
    stats = collections.Counter()
    repl = []
    for p in range(len(prod)):
        q = int(round(ocr_of_prod(p)))
        if q < 0 or q >= len(ocr):
            stats["越界"] += 1
            continue
        # 局部锚点间距（可靠性）
        i = bisect.bisect_left(ap_, p)
        gap = (ap_[i] - ap_[i - 1]) if i > 0 else 999
        if gap < args.min_gap or gap > args.max_gap:
            stats["区间不可靠"] += 1
            continue
        if prod[p] == ocr[q]:
            stats["一致"] += 1
        else:
            stats["不一致"] += 1
            repl.append({"p": p, "mine": prod[p], "theirs": ocr[q], "q": q, "gap": gap})

    print()
    print("逐字比较:", dict(stats))
    print("不一致 %d 处 (%.2f%%)"
          % (stats["不一致"], 100.0 * stats["不一致"] / max(1, len(prod))))

    # ---------- 置信判定 ----------
    # 为避免 85 万次 count()，一次性建立识典 11 字窗口索引
    WL = 2 * WIN + 1
    wcount = collections.Counter()
    for i in range(len(ocr) - WL + 1):
        wcount[ocr[i:i + WL]] += 1

    judged = []
    for c in repl:
        p = c["p"]
        mine, theirs = c["mine"], c["theirs"]
        L = prod[max(0, p - WIN):p]
        R = prod[p + 1:p + 1 + WIN]
        # 窗口可能不足 WL（边界），用实际长度
        key_new = L + theirs + R
        key_old = L + mine + R
        if len(key_new) == WL:
            n_new = wcount.get(key_new, 0)
            n_old = wcount.get(key_old, 0)
        else:
            n_new = ocr.count(key_new)
            n_old = ocr.count(key_old)
        if n_new > 0 and n_old == 0:
            conf = "识典优"
        elif n_old > 0 and n_new == 0:
            conf = "我方优"
        elif n_new > n_old:
            conf = "识典较优"
        elif n_old > n_new:
            conf = "我方较优"
        else:
            conf = "难判"
        c["conf"] = conf
        c["n_new"] = n_new
        c["n_old"] = n_old
        judged.append(c)

    cs = collections.Counter(c["conf"] for c in judged)
    print("置信判定:", dict(cs))

    print()
    print("=" * 88)
    print("「识典优」样例")
    print("=" * 88)
    for c in [x for x in judged if x["conf"] == "识典优"][:25]:
        p = c["p"]
        print("  行%-6d %s -> %s   …%s…"
              % (char_line[p] + 1, c["mine"], c["theirs"], prod[max(0, p - 9):p + 10]))

    print()
    print("=" * 88)
    print("「我方优」样例")
    print("=" * 88)
    for c in [x for x in judged if x["conf"] == "我方优"][:15]:
        p = c["p"]
        print("  行%-6d 识典[%s] -> 我方[%s]   …%s…"
              % (char_line[p] + 1, c["theirs"], c["mine"], prod[max(0, p - 9):p + 10]))

    print()
    print("=" * 88)
    print("「难判」样例")
    print("=" * 88)
    for c in [x for x in judged if x["conf"] == "难判"][:15]:
        p = c["p"]
        print("  行%-6d 我方[%s]/识典[%s]  …%s…"
              % (char_line[p] + 1, c["mine"], c["theirs"], prod[max(0, p - 9):p + 10]))

    json.dump({"n_anchor": len(anchors), "stats": dict(stats),
               "conf": dict(cs), "repl": judged},
              open(os.path.join(BASE, "work", "bsf_fused_v3_report.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)
    print()
    print("已写 work/bsf_fused_v3_report.json")

    # ---------- 写出融合版 ----------
    if args.write:
        pick = [c for c in judged if c["conf"] in ("识典优", "识典较优")]
        cset = {c["p"]: c["theirs"] for c in pick}
        out = list(tlines)
        n_fixed = 0
        for ln, h in enumerate(line_han):
            if not h:
                continue
            start = sum(len(x) for x in line_han[:ln]) if ln < 3 else None
            # 直接按 char_line 反查
        # 逐行重建
        pos = 0
        for ln, h in enumerate(line_han):
            newh = list(h)
            changed = False
            for t in range(len(h)):
                if pos + t in cset:
                    newh[t] = cset[pos + t]
                    changed = True
                    n_fixed += 1
            if changed:
                orig = tlines[ln]
                # 保留行首非汉字部分（缩进、全角空格）
                m = re.match(r"^[^㐀-鿿]*", orig)
                pre = m.group(0) if m else ""
                # 保留行尾非汉字部分
                m2 = re.search(r"[^㐀-鿿]+$", orig)
                post = m2.group(0) if m2 else ""
                out[ln] = pre + "".join(newh) + post
            pos += len(h)
        bak = target + ".bak_before_fuse.txt"
        io.open(bak, "w", encoding="utf-8").write("\n".join(tlines))
        fused = target.replace("機械校對版", "機械校對版-雙源融合")
        io.open(fused, "w", encoding="utf-8").write("\n".join(out))
        print()
        print("已修正 %d 字" % n_fixed)
        print("备份:", bak)
        print("融合版:", fused)


if __name__ == "__main__":
    main()
