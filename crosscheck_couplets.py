# -*- coding: utf-8 -*-
"""用识典古籍 OCR 版的**目录区**交叉校验并修正《筆生花》首联表。

发现：识典 OCR 版卷首目录区完整列出 32 回的「回号 + 首联」，
且其首联与我方从《全文整理》提取的 bsf_couplets_merged.json 几乎逐字一致，
但**我方 OCR 有若干字级误识**（如「感神明」→「威神明」）。

本脚本：
1. 从识典 OCR 4 卷的目录区提取「第X回 + 首联」
2. 与 bsf_couplets_merged.json 逐字比对
3. 列出差异字，产出**候选修正表**
4. 同时统计识典目录里能确证的回次（用于回目次序验证）

产出 work/bsf_couplets_crosscheck.json
"""
import os, sys, io, re, json, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
CN = "零一二三四五六七八九"
RE_NUM = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")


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

    # 收集所有段落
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
                all_paras.append((f, s))
    print("总段落 %d" % len(all_paras))

    # 目录区 = 开头含「目錄/目录」的段落之后、连续若干段
    toc_start = None
    for i, (f, s) in enumerate(all_paras):
        if "目錄" in s or "目录" in s:
            toc_start = i
            break
    print("目录起点段: %s" % toc_start)

    # 目录区：从前 200 段内找，直到出现明显正文
    toc = all_paras[toc_start:toc_start + 200] if toc_start is not None else all_paras[:200]

    # 从目录段落中提取 回号 -> 首联
    # 目录里首联紧跟回号，夹注用（…）
    ro = {}
    cur = None
    for f, s in toc:
        # 去夹注
        s2 = re.sub(r"[（(][^）)]*[）)]", "", s)
        for m in RE_NUM.finditer(s2):
            v = cv(m.group(1))
            if not (1 <= v <= 32):
                continue
            after = s2[m.end():]
            h = "".join(HAN.findall(after))
            if h and v not in ro:
                ro[v] = h
    print()
    print("=" * 88)
    print("识典 OCR 目录区提取的首联")
    print("=" * 88)
    for v in sorted(ro):
        print("  第%2d回  %s" % (v, ro[v][:30]))

    # ---------- 与我方首联表比对 ----------
    mine = {int(k): v for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    print()
    print("=" * 88)
    print("逐回比对（识典 OCR vs 我方《全文整理》表）")
    print("=" * 88)
    diffs = []
    for v in sorted(ro):
        if v not in mine:
            print("  第%2d回  我方无此回" % v)
            continue
        a = ro[v]
        b = mine[v]
        # 取等长前缀比较
        n = min(len(a), len(b))
        same = sum(1 for i in range(n) if a[i] == b[i])
        ratio = same / float(max(len(a), len(b)))
        sm = difflib.SequenceMatcher(None, a, b)
        ops = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                ops.append("%s:%s→%s" % (tag, a[i1:i2], b[j1:j2]))
        flag = "OK " if ratio >= 0.75 else ("~~ " if ratio >= 0.5 else "!! ")
        print("  %s第%2d回 一致率%.2f  识典=%s" % (flag, v, ratio, a[:26]))
        if ratio < 0.95:
            print("           我方 =%s" % b[:26])
            if ops:
                print("           差异: %s" % " | ".join(ops[:8]))
        if ratio < 0.75:
            diffs.append({"v": v, "ro": a, "mine": b, "ratio": round(ratio, 3),
                          "ops": ops})

    print()
    print("一致率 < 0.75 的回: %s" % [x["v"] for x in diffs])
    avg = sum(sum(1 for i in range(min(len(ro[v]), len(mine[v])))
                  if ro[v][i] == mine[v][i]) / float(max(len(ro[v]), len(mine[v])))
              for v in ro if v in mine) / float(len([v for v in ro if v in mine]))
    print("平均一致率: %.4f" % avg)

    json.dump({"ro": {str(k): v for k, v in ro.items()},
               "mine": {str(k): v for k, v in mine.items()},
               "low": diffs, "avg": round(avg, 4)},
              open(os.path.join(BASE, "work", "bsf_couplets_crosscheck.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_couplets_crosscheck.json")


if __name__ == "__main__":
    main()
